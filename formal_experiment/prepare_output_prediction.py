"""离线准备四份真实 trace 的输出矩；运行时只读取已经冻结的两个观察字段。

每份数据按会话随机分成 40%训练、20%验证、40%回放。验证集选择 MLP 训练轮数，
合并训练集和验证集重训后保存模型并预测回放集；不修改原始数据。
"""
from __future__ import annotations

import argparse
import random
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from formal_experiment.generate_trace import _raw_source_path
from formal_experiment.utils import iter_jsonl, read_json, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent
MLP_MODEL_DIR = Path("Model/MLP")
SPLIT_SEED = 42
TOKENS_PER_BLOCK = 16
PREFIX_BLOCKS = 32
MIN_BLOCK_ROWS = 5
EMBEDDING_DIM = 8
HIDDEN_DIM = 64
BATCH_SIZE = 2048
LEARNING_RATE = .003
L2_ALPHA = .1
INPUT_FIELDS = ("prompt_length", "turn", "scenario", "hash_ids")


# reviewed
def _load_source(path, source, max_model_len):
    # ------------------------------------------------------ #
    # 1. 读取原始请求
    # ------------------------------------------------------ #
    raw = pd.DataFrame(iter_jsonl(path), columns=[
        "chat_id", "parent_chat_id", "timestamp", "input_length", "output_length", "turn", "hash_ids",
    ])
    integer_columns = ["chat_id", "parent_chat_id", "input_length", "output_length"]
    raw[integer_columns] = raw[integer_columns].astype("int64")
    assert raw["chat_id"].is_unique, "duplicate chat_id"
    # ------------------------------------------------------ #
    # 2. 识别conversation
    # ------------------------------------------------------ #
    raw["parent_chat_id"] = raw["parent_chat_id"].where(raw["parent_chat_id"] >= 0, raw["chat_id"])
    assert raw["parent_chat_id"].isin(raw["chat_id"]).all(), "missing raw ancestor"
    chat_parent_map = dict(zip(raw["chat_id"], raw["parent_chat_id"]))

    def find_root_chat_id(chat_id):
        root_id = chat_id
        visited_chat_ids = set()
        while root_id != chat_parent_map[root_id]:
            # 检查环路
            if root_id in visited_chat_ids:
                raise ValueError("cycle in raw conversation")
            visited_chat_ids.add(root_id)
            root_id = chat_parent_map[root_id]
        for chat_id in visited_chat_ids:
            chat_parent_map[chat_id] = root_id
        return root_id

    # ------------------------------------------------------ #
    # 3. 过滤掉不合法的请求
    # ------------------------------------------------------ #
    df = raw.loc[(raw["input_length"] > 0) & (raw["output_length"] > 0)
                 & (raw["input_length"] <= max_model_len - raw["output_length"])].copy()
    df.insert(0, "scenario", source)
    df.rename(columns={"timestamp": "time", "input_length": "prompt_length"}, inplace=True)
    df["conversation"] = df["chat_id"].map(find_root_chat_id)
    df.drop(columns=["chat_id", "parent_chat_id"], inplace=True)
    return df


# reviewed
def load_sources(root, max_model_len):
    """按 manifest 顺序将原始请求读入 DataFrame。"""
    manifest = read_json(root / "data/source_manifest.json")
    # 只使用 manifest 中的原始数据项，避免把预测后的回放段用于重新训练。
    # senario_order用于决定one-hot编码顺序
    scenario_order = [item["scenario"] for item in manifest["files"] if "source_scenarios" not in item]
    dfs = [_load_source(_raw_source_path(root, source), source, max_model_len) for source in scenario_order]
    return pd.concat(dfs, ignore_index=True), scenario_order


# reviewed
def split_by_conversation(df, scenario_order):
    """每个来源按会话数切分 40%/20%/40%，用 0、1、2 标记训练、验证、回放。"""
    rng = np.random.RandomState(SPLIT_SEED)
    df["split"] = np.int8(-1)
    for scenario in scenario_order:
        source_df = df.loc[df["scenario"] == scenario]
        # 划分训练集+验证集和测试集
        development, heldout = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=rng)
                                    .split(source_df, groups=source_df["conversation"]))
        development = source_df.iloc[development]
        # 划分训练集和验证集
        train, validation = next(GroupShuffleSplit(n_splits=1, test_size=1 / 3, random_state=rng)
                                 .split(development, groups=development["conversation"]))
        df.loc[development.index[train], "split"] = 0
        df.loc[development.index[validation], "split"] = 1
        df.loc[source_df.index[heldout], "split"] = 2
    return df


# reviewed
def to_model_data(df):
    """从请求表取出原始输入特征和训练目标。"""
    return {"scenario": df["scenario"].to_numpy(dtype=str),
            "prompt_length": df["prompt_length"].to_numpy(dtype=np.int32),
            "output_length": df["output_length"].to_numpy(dtype=np.int32),
            "turn": df["turn"].to_numpy(dtype=np.int32),
            "hash_ids": df["hash_ids"].to_numpy()}


@dataclass
class RequestPreprocessor:
    """用训练子集确定来源编码、前缀词表和标准化参数。"""

    scenario_order: list[str]
    tokens_per_block: int
    prefix_blocks: int
    feature_center: np.ndarray
    feature_scale: np.ndarray
    target_center: dict[str, np.ndarray]
    target_scale: dict[str, np.ndarray]
    vocabularies: dict[str, dict[int, int]]

    # reviewed
    @staticmethod
    def _pad_prefixes(prompt_lengths, hash_ids, tokens_per_block, prefix_blocks):
        """筛选出每个请求的前缀块编号，按行填充到固定长度。"""
        prefixes = np.full(shape=(len(prompt_lengths), prefix_blocks), fill_value=-1, dtype=np.int32)
        for row_index, (prompt_length, blocks) in enumerate(zip(prompt_lengths, hash_ids, strict=True)):
            # 只保留完整包含16个token的块, 不使用最后一个块, 最多prefix_blocks个块, 不足的用-1填充
            block_count = max(0, min(prompt_length // tokens_per_block, len(blocks) - 1, prefix_blocks))
            prefixes[row_index, :block_count] = blocks[:block_count]
        return prefixes
    # reviewed
    @classmethod
    def fit(cls, data, scenario_order):
        # data:
        # {
        #     "scenario": ["to_b", "coder", "to_b"],
        #     "prompt_length": [32, 48, 64],        # 输入 token 数
        #     "turn":     [1,      1,       2],      # 轮次
        #     "output_length": [20, 50, 30],        # 实际输出 token 数
        #     "hash_ids": [[11, 12], [21, 22, 23], [11, 12, 13, 14]],
        # }
        # ------------------------------------------------------ #
        # 1. 计算输入特征的均值和标准差
        # ------------------------------------------------------ #
        numeric = np.log1p(np.column_stack([data["prompt_length"], data["turn"]]))
        feature_center = numeric.mean(axis=0)
        feature_scale = np.maximum(numeric.std(axis=0), 1e-8)
        # ------------------------------------------------------ #
        # 2. 计算target
        # ------------------------------------------------------ #
        output_length = data["output_length"].astype(float)
        target = np.column_stack([output_length, output_length * output_length])
        # ------------------------------------------------------ #
        # 3. 截断, pad 前缀块
        # ------------------------------------------------------ #
        prefixes = cls._pad_prefixes(data["prompt_length"], data["hash_ids"], TOKENS_PER_BLOCK, PREFIX_BLOCKS)
        # ------------------------------------------------------ #
        # 4. 按来源计算 target 的均值和标准差，以及前缀块词表
        # ------------------------------------------------------ #
        target_center, target_scale, vocabularies = {}, {}, {}
        next_embedding_index = 2  # PAD=0，UNK=1。
        for scenario in scenario_order:
            # 取出当前senario的target, 计算均值和标准差
            source_mask = data["scenario"] == scenario
            source_target = target[source_mask]
            target_center[scenario] = source_target.mean(axis=0)
            target_scale[scenario] = np.maximum(source_target.std(axis=0), 1.)
            # 统计当前senario的前缀块出现次数, 只保留出现次数大于等于MIN_BLOCK_ROWS的前缀块
            counts = Counter()
            for request_blocks in prefixes[source_mask]:
                counts.update({block_id for block_id in request_blocks if block_id >= 0})
            keys = sorted(block_id for block_id, count in counts.items() if count >= MIN_BLOCK_ROWS)
            # e.g. {"to_b": {11: 2, 12: 3}, "coder": {21: 4, 22: 5, 23: 6}}
            vocabularies[scenario] = {int(block_id): embedding_index
                                      for embedding_index, block_id in enumerate(keys, start=next_embedding_index)}
            next_embedding_index += len(keys)
        return cls(list(scenario_order), TOKENS_PER_BLOCK, PREFIX_BLOCKS, feature_center, feature_scale,
                   target_center, target_scale, vocabularies)
# reviewed
    def transform(self, prompt_lengths, turn, scenario, hash_ids, *, device):
        # 1. 归一化数值特征
        numeric = (np.log1p(np.column_stack([prompt_lengths, turn])) - self.feature_center) / self.feature_scale
        # 2. one-hot 编码source e.g. to_b, coder, ...
        source_categories = pd.Categorical(scenario, categories=self.scenario_order)
        if source_categories.isna().any():
            raise ValueError("scenario must contain known source names")
        one_hot = pd.get_dummies(source_categories, dtype=np.float32).to_numpy()
        numeric_features = np.column_stack([numeric, one_hot]).astype(np.float32)
        # 3. 填充前缀块编号, shape=(len(prompt_lengths), self.prefix_blocks)
        prefixes = self._pad_prefixes(prompt_lengths, hash_ids, self.tokens_per_block, self.prefix_blocks)
        block_indices = np.zeros(prefixes.shape, dtype=np.int64)
        for row_index, (scenario_name, request_blocks) in enumerate(zip(source_categories, prefixes, strict=True)):
            vocabulary = self.vocabularies[scenario_name]
            block_indices[row_index] = [0 if block_id < 0 else vocabulary.get(block_id, 1)
                                        for block_id in request_blocks.tolist()]
        return torch.as_tensor(numeric_features, device=device), torch.as_tensor(block_indices, device=device)
    # reviewed
    def transform_targets(self, output_length, scenario):
        output_length = output_length.astype(float)
        target = np.column_stack([output_length, output_length * output_length])
        for scenario_name in self.scenario_order:
            source_mask = scenario == scenario_name
            target[source_mask] = (target[source_mask] - self.target_center[scenario_name]) / self.target_scale[
                scenario_name]
        return target.astype(np.float32)
    # reviewed
    def restore_moments(self, moments, scenario):
        """原地还原预测矩的量纲。"""
        for scenario_name in self.scenario_order:
            source_mask = scenario == scenario_name
            moments[source_mask] = (
                    moments[source_mask] * self.target_scale[scenario_name] + self.target_center[scenario_name]
            )
    # reviewed
    def state_dict(self):
        return {"scenario_order": self.scenario_order,
                "tokens_per_block": self.tokens_per_block,
                "prefix_blocks": self.prefix_blocks,
                "feature_center": torch.from_numpy(self.feature_center),
                "feature_scale": torch.from_numpy(self.feature_scale),
                "target_center": {scenario: torch.from_numpy(value) for scenario, value in self.target_center.items()},
                "target_scale": {scenario: torch.from_numpy(value) for scenario, value in self.target_scale.items()},
                "vocabularies": self.vocabularies}
    # reviewed
    @classmethod
    def from_state_dict(cls, state):
        return cls(scenario_order=state["scenario_order"],
                   tokens_per_block=state["tokens_per_block"],
                   prefix_blocks=state["prefix_blocks"],
                   feature_center=state["feature_center"].numpy(),
                   feature_scale=state["feature_scale"].numpy(),
                   target_center={scenario: value.numpy() for scenario, value in state["target_center"].items()},
                   target_scale={scenario: value.numpy() for scenario, value in state["target_scale"].items()},
                   vocabularies=state["vocabularies"])

# reviewed
class BlockMomentMLP(nn.Module):
    """逐块 embedding 与 64→64 MLP。"""

    def __init__(self, embedding_count, prefix_blocks, numeric_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_count, EMBEDDING_DIM, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(prefix_blocks * EMBEDDING_DIM + numeric_dim, HIDDEN_DIM),
                                 nn.ReLU(), nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
                                 nn.Linear(HIDDEN_DIM, 2))

    def forward(self, numeric_features, block_indices):
        return self.mlp(torch.cat([numeric_features, self.embedding(block_indices).flatten(1)], dim=1))


class OutputMomentPredictor:
    """组合预处理和网络，直接预测原始请求的两个输出矩。"""

    def __init__(self, preprocessor, max_model_len):
        self.preprocessor = preprocessor
        self.max_model_len = max_model_len
        embedding_count = 2 + sum(len(vocabulary) for vocabulary in preprocessor.vocabularies.values())
        self.network = BlockMomentMLP(embedding_count, preprocessor.prefix_blocks, 2 + len(preprocessor.scenario_order))
    # reviewed
    def save(self, path):
        torch.save({"state_dict": self.network.state_dict(), "max_model_len": self.max_model_len,
                    "preprocessor": self.preprocessor.state_dict()}, path)
    # reviewed
    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        predictor = cls(RequestPreprocessor.from_state_dict(saved["preprocessor"]), saved["max_model_len"])
        predictor.network.load_state_dict(saved["state_dict"])
        predictor.network.eval()
        return predictor
    # reviewed
    def predict(self, prompt_lengths, turn, scenario, hash_ids):
        """接收输入长度、轮次、来源名和原始哈希序列。"""
        prompt_lengths, scenario = np.asarray(prompt_lengths), np.asarray(scenario)
        inputs = self.preprocessor.transform(prompt_lengths, turn, scenario, hash_ids,
                                             device=self.network.embedding.weight.device)
        return self._predict_prepared(inputs, prompt_lengths, scenario)
    # reviewed
    def _predict_prepared(self, inputs, prompt_lengths, scenario):
        self.network.eval()
        numeric_features, block_indices = inputs
        moments = np.empty((len(prompt_lengths), 2))
        with torch.inference_mode():
            for start in range(0, len(prompt_lengths), 4096):
                batch = slice(start, start + 4096)
                moments[batch] = self.network(numeric_features[batch], block_indices[batch]).cpu().numpy()
        self.preprocessor.restore_moments(moments, scenario)
        upper = self.max_model_len - prompt_lengths
        moments[:, 0] = np.clip(moments[:, 0], 1, upper)
        moments[:, 1] = np.clip(moments[:, 1], moments[:, 0] ** 2, (upper + 1) * moments[:, 0] - upper)
        assert np.isfinite(moments).all()
        return moments

# reviewed
def fit_model(df, max_model_len, *, scenario_order, epochs=80, validation_df=None):
    """来源均衡采样；有验证集时选训练轮数，否则按给定轮数重训。"""
    # ------------------------------------------------------ #
    # 1. 准备训练数据和网络
    # ------------------------------------------------------ #
    torch.manual_seed(SPLIT_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # ------------------------------------------------------ #
    data = to_model_data(df)
    preprocessor = RequestPreprocessor.fit(data, scenario_order)
    predictor = OutputMomentPredictor(preprocessor, max_model_len)
    # ------------------------------------------------------ #
    network = predictor.network.to(device)
    # ------------------------------------------------------ #
    numeric_features, block_indices = preprocessor.transform(*(data[key] for key in INPUT_FIELDS), device=device)
    target = torch.as_tensor(preprocessor.transform_targets(data["output_length"], data["scenario"]), device=device)
    # e.g. {"to_b": [0, 2, 5], "coder": [1, 3, 4]}
    source_indices = {scenario: np.flatnonzero(data["scenario"] == scenario) for scenario in scenario_order}
    # ------------------------------------------------------ #
    optimizer = torch.optim.Adam([
        {"params": [p for p in network.parameters() if p.ndim > 1], "weight_decay": L2_ALPHA / BATCH_SIZE},
        {"params": [p for p in network.parameters() if p.ndim == 1], "weight_decay": 0.},
    ], lr=LEARNING_RATE, foreach=False)
    # ------------------------------------------------------ #
    # 每个source采样相同数量的请求，对于较少的source，进行重采样
    count, rng = max(map(len, source_indices.values())), np.random.default_rng(4242)
    best_loss, best_epoch, stale, scores = float("inf"), epochs, 0, []
    # ------------------------------------------------------ #
    if validation_df is not None:
        valid_data = to_model_data(validation_df)
        valid_inputs = preprocessor.transform(*(valid_data[key] for key in INPUT_FIELDS), device=device)
        valid_output_length = valid_data["output_length"].astype(float)
        valid_target = np.column_stack([valid_output_length, valid_output_length * valid_output_length])
        valid_source_masks = {scenario: valid_data["scenario"] == scenario for scenario in scenario_order}
    # ------------------------------------------------------ #
    # 2. 训练网络
    # ------------------------------------------------------ #
    for epoch in range(1, epochs + 1):
        network.train()
        # e.g. source_indices = {"to_b": [0, 2, 4], "coder": [1, 3]}，count = 3。
        # coder 有放回抽到 [3, 1, 3] 后，与 to_b 的行号拼接为 [0, 2, 4, 3, 1, 3]。
        # 打乱后，order 可能是 [3, 0, 1, 4, 3, 2]。
        order = rng.permutation(np.concatenate([rng.choice(source_rows, size=count, replace=True)
                                                if len(source_rows) < count else source_rows
                                                for source_rows in source_indices.values()]))
        order = torch.as_tensor(order, device=device)
        losses = []
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.param_groups[0]["weight_decay"] = L2_ALPHA / len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(network(numeric_features[batch], block_indices[batch]), target[batch])
            losses.append(loss.detach())
            loss.backward()
            optimizer.step()
        assert torch.isfinite(torch.stack(losses)).all().item(), "non-finite prediction training loss"
        # ------------------------------------------------------ #
        # 3. 验证集评估
        # ------------------------------------------------------ #
        if validation_df is not None:
            predicted = predictor._predict_prepared(valid_inputs, valid_data["prompt_length"], valid_data["scenario"])
            source_losses = []
            # 对于每个来源，计算预测矩与真实矩的均方误差，并按来源均值汇总为总损失。
            for scenario, source_mask in valid_source_masks.items():
                errors = (predicted[source_mask] - valid_target[source_mask]) / preprocessor.target_center[scenario]
                source_losses.append(np.mean(errors ** 2))
            score = float(np.mean(source_losses))
            scores.append({"epoch": epoch, "loss": score})
            # 提前停止
            if score < best_loss - 1e-5:
                best_loss, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"epoch={epoch}: validation loss={score:.6f}", flush=True)
            if epoch >= 20 and stale >= 12:
                break
    network.eval()
    return predictor, best_epoch, scores

# reviewed
def evaluate_predictions(df, scenario_order):
    """计算测试集的预测矩与真实矩的误差指标。"""
    report = {}
    for scenario in scenario_order:
        source_df = df.loc[df["scenario"] == scenario]
        output_length = source_df["output_length"].to_numpy(dtype=float)
        report[scenario] = {"request_count": len(output_length)}
        for column, target, label in (("observed_mean_o", output_length, "mean_o"),
                                      ("observed_second_moment_o", output_length * output_length, "second_moment_o")):
            error = source_df[column].to_numpy() - target
            report[scenario][label] = {"wape": float(np.abs(error).sum() / target.sum()),
                                       "nrmse": float(np.sqrt(np.mean(error * error)) / target.mean()),
                                       "bias": float(error.sum() / target.sum())}
    # 对于所有来源，计算平均指标
    report["macro"] = {label: {metric: float(np.mean([row[label][metric] for row in report.values()]))
                               for metric in ("wape", "nrmse", "bias")}
                       for label in ("mean_o", "second_moment_o")}
    return report

# reviewed
def export_dataset(root, df, scenario_order, report, scenario="prediction"):
    """四份回放子集合并为 data/ 下一个数据集；保留各自相对时间并稳定排序。"""
    root = Path(root).resolve()
    df = df[["time", "scenario", "prompt_length", "output_length", "observed_mean_o", "observed_second_moment_o"]].rename(
        columns={"time": "timestamp", "scenario": "source_scenario", "prompt_length": "input_length"}
    )
    df["timestamp"] = df["timestamp"].astype(float)
    df["timestamp"] = df["timestamp"] - df.groupby("source_scenario", sort=False)["timestamp"].transform("min")
    df.sort_values("timestamp", kind="stable", inplace=True)
    if scenario == "prediction_128k":
        heldout_path = root / "data" / "heldout" / f"qwen_{scenario}.jsonl.gz"
        write_jsonl(heldout_path, (dict(zip(df.columns, values)) for values in df.itertuples(index=False, name=None)))
        indices = random.Random(42).sample(range(len(df)), len(df) // 5)
        df = df.iloc[sorted(indices)]
    rows = (dict(zip(df.columns, values)) for values in df.itertuples(index=False, name=None))
    # 写入数据集
    dataset_path = root / "data" / f"qwen_{scenario}.jsonl.gz"
    write_jsonl(dataset_path, rows)
    # 更新 manifest
    manifest_path = root / "data/source_manifest.json"
    manifest = read_json(manifest_path)
    entry = {"scenario": scenario, "source_scenarios": scenario_order,
             "file": dataset_path.name, "rows": len(df), "bytes": dataset_path.stat().st_size,
             "timestamp_min": float(df["timestamp"].min()), "timestamp_max": float(df["timestamp"].max())}
    manifest["files"] = [item for item in manifest["files"] if item["scenario"] != scenario] + [entry]
    write_json(manifest_path, manifest)
    write_json(root / MLP_MODEL_DIR / f"qwen_{scenario}_report.json", report)
    return dataset_path

# reviewed
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "prediction.json")
    args = parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    # 先缓存浮点常量，避免 NumPy 在 CPU 极小数归零模式下重新探测。
    np.finfo(np.float32), np.finfo(np.float64)
    torch.set_flush_denormal(True)
    # ------------------------------------------------------ #
    # 1. 读取原始数据，按会话划分训练、验证和回放集。
    # ------------------------------------------------------ #
    root = args.config.resolve().parent
    config = read_json(args.config)
    max_length = config["engine"]["max_model_len"]
    scenario = next(task["scenario"] for task in config["tasks"] if task["id"] == "prediction")
    df, scenario_order = load_sources(root, max_length)
    df = split_by_conversation(df, scenario_order)
    train_df = df.loc[df["split"] == 0]
    validation_df = df.loc[df["split"] == 1]
    replay_df = df.loc[df["split"] == 2].copy()
    del df
    # ------------------------------------------------------ #
    # 2. 验证集选择训练轮数，再合并训练集和验证集重训。
    # ------------------------------------------------------ #
    predictor, epochs, scores = fit_model(train_df, max_length, scenario_order=scenario_order,
                                          validation_df=validation_df)
    print(f"selected {epochs} epochs; refitting train+validation", flush=True)
    predictor, _, _ = fit_model(pd.concat([train_df, validation_df]), max_length,
                                scenario_order=scenario_order, epochs=epochs)
    # ------------------------------------------------------ #
    # 3. 冻结回放段的两个矩，导出数据和评估报告。
    # ------------------------------------------------------ #
    predictor.network.cpu()
    model_path = root / MLP_MODEL_DIR / f"qwen_{scenario}_model.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    predictor.save(model_path)
    # ------------------------------------------------------ #
    replay_data = to_model_data(replay_df)
    predicted = predictor.predict(*(replay_data[key] for key in INPUT_FIELDS))
    replay_df[["observed_mean_o", "observed_second_moment_o"]] = predicted
    # ------------------------------------------------------ #
    report = {"model": {"type": "block_embedding_mlp", "file": model_path.name, "embedding_dim": EMBEDDING_DIM,
                        "hidden_layers": [HIDDEN_DIM, HIDDEN_DIM], "min_block_rows": MIN_BLOCK_ROWS,
                        "learning_rate": LEARNING_RATE, "alpha": L2_ALPHA, "batch_size": BATCH_SIZE,
                        "epochs": epochs, "training_device": "cuda" if torch.cuda.is_available() else "cpu",
                        "torch_version": torch.__version__}, "validation_scores": scores,
              "split": {"method": "conversation_group_per_scenario", "seed": SPLIT_SEED,
                        "train": len(train_df), "validation": len(validation_df), "heldout": len(replay_df)},
              "metrics": evaluate_predictions(replay_df, scenario_order)}
    dataset_path = export_dataset(root, replay_df, scenario_order, report, scenario)
    print(f"predicted {len(replay_df)} requests; dataset: {dataset_path}", flush=True)


if __name__ == "__main__":
    main()
