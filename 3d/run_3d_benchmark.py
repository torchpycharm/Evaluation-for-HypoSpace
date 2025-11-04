import sys
import json
import argparse
import os
import re
import yaml
import random
import numpy as np
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional, Any
from datetime import datetime
from scipy import stats
from collections import deque
import csv
import traceback
import openai
# Add parent directory to path if needed
sys.path.append(str(Path(__file__).parent))

from modules.llm_interface import LLMInterface, OpenRouterLLM, OpenAILLM, AnthropicLLM


class Structure3D:
    """
    3D结构表示类（与数据集生成器中的结构相同）
    用于表示和处理三维空间中的方块结构
    
    主要功能：
    1. 规范化和验证3D结构数据
    2. 处理不同大小的层
    3. 提供结构的基本属性（高度、形状等）
    """
    
    def __init__(self, layers: List[List[List[int]]]):
        """
        初始化3D结构
        
        参数:
            layers: 三维列表，表示结构的各个层
                   - 第一维：层级（从底到顶）
                   - 第二维：行
                   - 第三维：列
                   值为1表示有方块，0表示空白
        """
        # 验证并初始化空结构
        if not layers:
            self.layers = []
            self.height = 0
            self.shape = (0, 0)
            return
            
        # 计算所有层中的最大尺寸
        max_rows = 0
        max_cols = 0
        for layer in layers:
            if layer:  # 非空层
                max_rows = max(max_rows, len(layer))
                for row in layer:
                    if row:  # 非空行
                        max_cols = max(max_cols, len(row))
        
        # Pad all layers to have consistent shape
        self.layers = []
        for layer in layers:
            # Create padded layer
            padded_layer = np.zeros((max_rows, max_cols), dtype=int)
            for i, row in enumerate(layer[:max_rows]):
                for j, val in enumerate(row[:max_cols]):
                    padded_layer[i, j] = val
            self.layers.append(padded_layer)
        
        self.height = len(self.layers)
        self.shape = (max_rows, max_cols) if self.layers else (0, 0)
        
    def to_string(self) -> str:
        """Convert to string representation for LLM."""
        result = []
        for i, layer in enumerate(self.layers):
            result.append(f"Layer {i+1}:")
            for row in layer:
                result.append(" ".join(str(cell) for cell in row))
        return "\n".join(result)
    
    def get_top_view(self) -> np.ndarray:
        """Get top view (OR of all layers)."""
        if not self.layers:
            return np.zeros((0, 0), dtype=int)
        
        # All layers should have the same shape after constructor normalization
        # But add extra safety check
        top = np.zeros_like(self.layers[0], dtype=int)
        for L in self.layers:
            if L.shape == top.shape:
                top |= (L.astype(bool)).astype(int)
            else:
                # This shouldn't happen after normalization, but handle gracefully
                min_rows = min(L.shape[0], top.shape[0])
                min_cols = min(L.shape[1], top.shape[1])
                top[:min_rows, :min_cols] |= (L[:min_rows, :min_cols].astype(bool)).astype(int)
        return top
    
    
    def normalize(self) -> 'Structure3D':
        """Remove trailing all-zero layers from the top."""
        if not self.layers:
            return Structure3D([])
        
        # Find the highest non-zero layer
        last_non_zero = -1
        for i in range(len(self.layers) - 1, -1, -1):
            if np.any(self.layers[i] != 0):
                last_non_zero = i
                break
        
        # If all layers are zero, return single zero layer to maintain grid shape
        if last_non_zero == -1:
            return Structure3D([self.layers[0] * 0])  # Keep dimensions but all zeros
        
        # Return structure with only layers up to last non-zero
        return Structure3D([layer.tolist() for layer in self.layers[:last_non_zero + 1]])
    
    def get_hash(self) -> str:
        """Get hash for comparison - normalized to ignore trailing zero layers."""
        import hashlib
        
        # Normalize structure before hashing
        normalized = self.normalize()
        
        if not normalized.layers:
            return "empty000"
        
        # Stack layers into 3D array for stable hashing
        arr = np.stack(normalized.layers, axis=0).astype(np.uint8)
        h = hashlib.md5()
        h.update(arr.tobytes())
        h.update(np.array(arr.shape, dtype=np.int64).tobytes())
        return h.hexdigest()[:8]


class Benchmark3D:
    """
    3D结构发现基准测试类
    
    主要功能：
    1. 加载和管理测试数据集
    2. 执行基准测试实验
    3. 评估LLM的性能
    4. 生成详细的测试报告
    
    评估指标包括：
    - 解析成功率 (Parse Success Rate)
    - 有效结构率 (Valid Rate)
    - 新颖性率 (Novelty Rate)
    - 结构恢复率 (Recovery Rate)
    - Token使用统计
    - 成本统计
    """
    
    def __init__(self, dataset_path: str, test_mode: bool = False):
        """
        初始化基准测试环境
        
        参数:
            dataset_path: 数据集文件的路径，应为JSON格式
            test_mode: 如果为True，则跳过数据集加载（用于测试）
            
        数据集结构：
        {
            "metadata": {
                "grid_size": int,
                "max_blocks": int,
                "max_height": int,
                ...
            },
            "observation_sets": [
                {
                    "observation_id": str,
                    "observation": str,
                    "ground_truth_structures": [...],
                    ...
                },
                ...
            ]
        }
        """
        if not test_mode:
            # 加载完整数据集
            with open(dataset_path, 'r') as f:
                self.complete_dataset = json.load(f)
            
            # 提取元数据和观察集合
            self.metadata = self.complete_dataset.get('metadata', {})
        else:
            # 测试模式：使用空数据
            self.complete_dataset = {"metadata": {}, "observation_sets": []}
        self.all_observation_sets = self.complete_dataset.get('observation_sets', [])
        
        print(f"Loaded dataset with {len(self.all_observation_sets)} observation sets")
        # --- 跨样本自适应温度学习相关状态
        self.sample_summaries = deque(maxlen=5)  # 存放最近 K 个样本的紧凑摘要
        self.global_seen_hashes = set()

        # 温度/策略超参数
        self.T_min = 0.1
        self.T_max = 0.9
        self.temp0 = 0.2
        self.alpha_q = 0.4        # n_queries -> base temp 衰减速度
        self.lambda_hist = 0.6    # 历史影响强度
        self.smoothing = 0.5      # 对上一次温度的平滑系数（0-1）

        # 指标权重与映射系数
        self.weights = {'valid': 0.45, 'novelty': 0.35, 'recovery': 0.2}
        self.targets = {'valid': 0.9, 'novelty': 0.25, 'recovery': 0.9}
        self.alpha_v = 0.8
        self.alpha_n = 0.6
        self.alpha_r = 0.6

        # 历史窗口大小（与 deque.maxlen 保持一致）
        self.history_window = self.sample_summaries.maxlen
        # 记录上一次计算的温度（用于平滑防震）
        self.last_temp = None
    
    # ------------------ 自适应温度相关方法 ------------------
    def _clamp_temp(self, v: float) -> float:
        return max(self.T_min, min(self.T_max, v))

    def compute_base_temp_by_nqueries(self, n_queries: int) -> float:
        """
        Compute base temperature from n_queries using the curve:

            y = 1 - exp(-alpha_q * n)

        The value y is in [0, 1) for n >= 0. We map this fraction linearly
        into the temperature range [T_min, T_max]:

            base = T_min + (T_max - T_min) * y

        Notes:
        - More queries -> larger y -> base moves towards T_max.
        - If n_queries <= 0 returns self.temp0 (initial temp).
        - Result is clamped to [T_min, T_max].
        """
        try:
            nq = max(0, int(n_queries))
        except Exception:
            nq = 0

        if nq <= 0:
            return float(self.temp0)

        # fraction in [0, 1)
        fraction = 1.0 - float(np.exp(-self.alpha_q * float(nq)))

        base = float(self.T_min) + (float(self.T_max) - float(self.T_min)) * fraction
        return self._clamp_temp(base)

    def aggregate_history(self) -> Dict[str, float]:
        """Aggregate recent sample_summaries into observed metrics.
        If no history, return targets so that delta=0.
        """
        if not self.sample_summaries:
            return dict(self.targets)

        # 使用简单加权（最近更重）
        weights = []
        vals_v = []
        vals_n = []
        vals_r = []
        # 指数权重 (gamma) 选择
        gamma = 0.8
        L = len(self.sample_summaries)
        for i, s in enumerate(self.sample_summaries):
            w = gamma ** (L - i - 1)
            weights.append(w)
            vals_v.append(s.get('valid_rate', 0.0) * w)
            vals_n.append(s.get('novelty_rate', 0.0) * w)
            vals_r.append(s.get('recovery_rate', 0.0) * w)

        total_w = sum(weights) if weights else 1.0
        return {
            'valid': sum(vals_v) / total_w,
            'novelty': sum(vals_n) / total_w,
            'recovery': sum(vals_r) / total_w
        }

    def compute_delta_from_metrics(self, valid: float, novelty: float, recovery: float) -> float:
        """Map aggregated metrics to a temperature delta (signed).
        Positive delta -> increase temp (more exploration).
        Negative delta -> decrease temp (more exploitation).
        """
        tv = self.targets['valid']
        tn = self.targets['novelty']
        tr = self.targets['recovery']

        diff_v = tv - valid
        diff_n = tn - novelty
        diff_r = tr - recovery

        delta_v = -self.alpha_v * diff_v # valid低于目标→降温
        delta_n = +self.alpha_n * diff_n # novelty低于目标→升温
        delta_r = -self.alpha_r * diff_r # recovery低于目标→降温

        delta = (
            self.weights['valid'] * delta_v +
            self.weights['novelty'] * delta_n +
            self.weights['recovery'] * delta_r
        )
        return float(delta)

    def get_final_temperature(self, n_queries: int) -> float:
        """Combine base temp from n_queries and history-derived delta to produce final temp.
        Also apply smoothing with last_temp to avoid oscillations.
        """
        base = self.compute_base_temp_by_nqueries(n_queries)
        agg = self.aggregate_history()
        delta = self.compute_delta_from_metrics(agg['valid'], agg['novelty'], agg['recovery'])

        # 历史影响随查询数缩放（queries越多，单次历史影响越小）
        s = 1.0 / np.sqrt(max(1, int(max(1, n_queries))))
        candidate = base + self.lambda_hist * delta * s
        # 平滑
        if self.last_temp is None:
            final = candidate
        else:
            final = self.smoothing * self.last_temp + (1.0 - self.smoothing) * candidate

        final = self._clamp_temp(final)
        self.last_temp = final
        return float(final)

    def update_sample_summary(self, summary: Dict[str, Any]) -> None:
        """Store compact summary of a sample for cross-sample learning.
        summary expected keys: valid_rate, novelty_rate, recovery_rate, n_queries, temp_used, optional seen_hashes
        """
        # sanitize
        s = {
            'valid_rate': float(summary.get('valid_rate', 0.0)),
            'novelty_rate': float(summary.get('novelty_rate', 0.0)),
            'recovery_rate': float(summary.get('recovery_rate', 0.0)),
            'n_queries': int(summary.get('n_queries', 0)),
            'temp_used': float(summary.get('temp_used', self.last_temp or self.temp0))
        }
        self.sample_summaries.append(s)
        # update global seen hashes if provided
        if 'seen_hashes' in summary and isinstance(summary['seen_hashes'], (list, set)):
            for h in summary['seen_hashes']:
                self.global_seen_hashes.add(h)

    # ------------------ 自适应温度方法结束 ------------------
    
    def sample_observation_sets(self, n_samples: int, observation_type: str = "top", 
                                seed: Optional[int] = None) -> List[Dict]:
        """
        从完整数据集中采样观察集合
        
        参数:
            n_samples: 要采样的观察集合数量
            observation_type: 观察类型，当前仅支持"top"（顶视图）
            seed: 随机种子，用于确保可重现性
            
        返回:
            List[Dict]: 采样得到的观察集合列表，每个字典包含：
                - observation_id: 观察ID
                - observation: 观察数据（顶视图编码）
                - ground_truth_structures: 对应的真实3D结构
                - n_compatible_structures: 兼容结构数量
                
        注意:
            - 如果请求的样本数大于可用观察集合数，会发出警告
            - 采样是随机的，但可以通过seed参数控制随机性
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Since we only have top view observations now, use all available sets
        filtered_sets = self.all_observation_sets
        
        n_available = len(filtered_sets)
        n_to_sample = min(n_samples, n_available)
        
        if n_to_sample < n_samples:
            print(f"Warning: Requested {n_samples} samples of type '{observation_type}' but only {n_available} available")
        
        if n_available == 0:
            print(f"Error: No observation sets of type '{observation_type}' found in dataset")
            return []
        
        print(f"Sampling {n_to_sample} observation sets of type '{observation_type}' from {n_available} available")
        
        sampled = random.sample(filtered_sets, n_to_sample)
        return sampled
    
    def _parse_observation(self, obs_data):
        """
        解析观察数据，支持两种格式
        
        参数:
            obs_data: 观察数据，可以是：
                     - 字符串：紧凑格式，由0和1组成
                     - 列表：二维数组格式
                     
        返回:
            np.ndarray: 解析后的二维数组表示的观察数据
            
        格式说明:
        1. 紧凑字符串格式:
           - 例如："100000000"表示3x3网格中左上角有一个方块
           - 字符串长度必须是完全平方数
        
        2. 列表格式:
           - 二维列表，如[[1,0,0], [0,0,0], [0,0,0]]
           - 直接表示网格状态
           
        工作原理:
        - 对于字符串格式：
          1. 计算网格大小（字符串长度的平方根）
          2. 将字符串转换为二维数组
        - 对于列表格式：
          直接转换为numpy数组
        """
        if isinstance(obs_data, str):
            # 紧凑格式：0和1组成的字符串
            length = len(obs_data)
            grid_size = int(length ** 0.5)  # 计算网格大小
            observation = []
            # 将一维字符串转换为二维数组
            for i in range(grid_size):
                row = [int(obs_data[i * grid_size + j]) for j in range(grid_size)]
                observation.append(row)
            return np.array(observation)
        elif isinstance(obs_data, list):
            # 旧格式：二维列表
            return np.array(obs_data)
        else:
            # Dictionary format from old observation sets
            return np.array(obs_data.get('observation', []))
    
    def create_prompt(self, observations, prior_structures=None) -> str:
        """
        根据观察数据创建LLM的提示词
        
        参数:
            observations: 观察数据，可以是以下格式：
                - 字符串：紧凑格式的顶视图
                - 列表：观察数据列表
                - 字典：包含观察数据的字典
            prior_structures: 之前生成的结构列表，用于避免重复
            
        返回:
            str: 格式化的提示词文本
            
        提示词结构：
        1. 任务说明和规则
        2. 观察数据的可视化
        3. 要求和约束条件
        4. 之前生成的结构（如果有）
        
        工作流程：
        1. 确定网格大小
        2. 解析观察数据
        3. 生成提示词模板
        4. 填充具体数据
        """
        # 从不同格式的观察数据中确定网格大小
        if isinstance(observations, str):
            # 字符串格式：计算平方根
            grid_size = int(len(observations) ** 0.5)
        elif isinstance(observations, list) and observations:
            if isinstance(observations[0], dict):
                # 字典格式：从observation字段获取
                obs_data = observations[0].get('observation', [])
                grid_size = len(obs_data) if obs_data else 3
            else:
                # 列表格式：解析第一个观察
                obs_data = self._parse_observation(observations[0])
                grid_size = obs_data.shape[0] if hasattr(obs_data, 'shape') else 3
        else:
            # 其他格式：直接解析
            obs_data = self._parse_observation(observations)
            grid_size = obs_data.shape[0] if hasattr(obs_data, 'shape') else 3
        # Get metadata for max height if available
        max_height = self.metadata.get('max_height', 3)
        prompt = f"""You are given observations of a 3D structure made of unit blocks on a {grid_size}x{grid_size} grid.
        Each observation shows a view of the structure from a specific angle.
        The maximum height of the structure is {max_height} layers.

        Observations (Top View - shows 1 if ANY layer has a block at that position):
        """
        # Handle both formats
        if isinstance(observations, str):
            # 处理紧凑字符串格式
            observation = self._parse_observation(observations)
            prompt += f"\nTop view:\n"
            for row in observation:
                prompt += " ".join(str(cell) for cell in row) + "\n"
        elif isinstance(observations, list):
            # 处理观察数据列表格式
            for i, obs in enumerate(observations):
                if isinstance(obs, dict):
                    # 从字典中提取观察数据
                    observation = np.array(obs['observation'])
                else:
                    # 解析其他格式的观察数据
                    observation = self._parse_observation(obs)
                prompt += f"\nTop view:\n"
                for row in observation:
                    prompt += " ".join(str(cell) for cell in row) + "\n"
        else:
            # Single observation dict
            observation = self._parse_observation(observations)
            prompt += f"\nTop view:\n"
            for row in observation:
                prompt += " ".join(str(cell) for cell in row) + "\n"
        
        # 添加之前生成的结构历史（如果有）
        # 这有助于模型避免生成重复的结构
        if prior_structures and len(prior_structures) > 0:
            prompt += "\n\nPrior 3D structure generated (do not repeat if avoidable):\n"
            for idx, struct in enumerate(prior_structures, 1):
                prompt += f"\nAttempt {idx}:\n"
                prompt += struct.to_string() + "\n"
        
        # 添加任务说明和规范
        prompt += f"""
        
        Task: Use physical reasoning to infer a valid 3D block structure that matches these observations.

        Structure specifications:
        - Grid size: {grid_size}x{grid_size}
        - Maximum height: {max_height} layers
        - The structure consists of solid unit blocks stacked from bottom to top
        - Each layer is a {grid_size}x{grid_size} grid where 1=block present, 0=empty space
        
        Critical Physical Constraints:
        1. Foundation Rule: Layer 1 (ground level) MUST contain blocks to support upper layers
        2. Gravity Rule: Every block MUST have a support block directly below it
           - A block at position (x,y) in Layer h requires a block at (x,y) in Layer h-1
           - Blocks cannot float or have gaps underneath them
        3. Observation Match: The top view (looking down) must show a block (1) wherever ANY layer has a block
        4. Height Limit: Structure cannot exceed {max_height} layers in height
        5. No Empty Layers: Remove any completely empty layers (all zeros)
        
        Reasoning Steps:
        1. Analyze the top view to identify all positions that must contain blocks
        2. Start from Layer 1 (bottom) and build up, ensuring each block is supported
        3. Consider multiple possible heights at each position
        4. Verify your structure satisfies all physical constraints
        5. Check that your top view matches the given observation
        """
        
        if prior_structures:
            prompt += f"""\n        6. Generate a DIFFERENT valid structure from the {len(prior_structures)} prior attempts shown above
        7. Two structures are considered equivalent if they have the same blocks in the same positions across all layers
        """
        
        prompt += f"""

        Provide your answer as a 3D structure with each layer specified.

        Output format:
        Structure:
        Layer 1:  (bottom layer - should contain at least one block)
        [row 1 values separated by spaces]
        [row 2 values separated by spaces]
        ...
        Layer 2:
        [row 1 values separated by spaces]
        [row 2 values separated by spaces]
        ...
        (continue for all layers needed, up to maximum {max_height} layers)
        
        Example of CORRECT output format for a 3x3 grid:
        Structure:
        Layer 1:
        1 0 1
        0 0 0
        1 0 1
        Layer 2:
        1 0 0
        0 0 0
        0 0 1
        
        Note: This represents a 3x3x2 structure where:
        - Layer 1 (bottom) has blocks at corners: (0,0), (0,2), (2,0), (2,2)
        - Layer 2 (top) has blocks at (0,0) and (2,2), both supported by blocks in Layer 1 below
        - Every '1' in Layer 2 has a '1' directly below it in Layer 1 (physical support requirement)
        - Uses spaces between digits (not commas or other separators)
        
        Self-Validation Steps (check before submitting):
        1. Verify Foundation: Layer 1 has blocks and is not empty
        2. Verify Support: Each block in layer N has a block below it in layer N-1
        3. Verify Top View: Looking down, you see a block (1) wherever ANY layer has a block
        4. Verify Height: Total layers ≤ {max_height}
        5. Verify Format: All rows use spaces between numbers ("1 0 1" not "1,0,1")
        
        Common INVALID Structures to Avoid:
        1. Empty bottom layer:
           Layer 1:         WRONG - no foundation
           0 0 0
           0 0 0
           0 0 0
        
        2. Floating blocks:
           Layer 1:        Layer 2:      WRONG - block at (0,0) has no support
           0 0 1          1 0 0
           0 0 0          0 0 0
           1 0 0          0 0 0
        
        3. Incorrect view matching:
           Top view:       Your structure:      WRONG - top view shows 1 but no layer has block
           1 0 0          Layer 1:
           0 0 0          0 0 0
           0 0 0          0 0 0
        
        4. Format errors:
           Layer 1:         WRONG - use spaces not commas
           1,0,1
           0,0,0
           1,0,1
        """
        return prompt

    
    def validate_structure_matches_observations(self, structure: Structure3D, observations) -> bool:
        """
        验证生成的3D结构是否与观察数据匹配
        
        参数:
            structure: 要验证的3D结构
            observations: 观察数据，可以是以下格式：
                        - 字符串：紧凑格式的顶视图
                        - 列表：包含多个观察的列表
                        - 字典：包含观察数据的字典
        
        返回:
            bool: 如果结构匹配所有观察数据返回True，否则返回False
        
        验证步骤：
        1. 解析观察数据
        2. 获取结构的相应视图
        3. 比较视图尺寸
        4. 比较视图内容
        
        失败条件：
        - 视图尺寸不匹配
        - 视图内容不一致
        - 缺少必要的观察数据
        """
        # 处理不同格式的观察数据
        if isinstance(observations, str):
            # 处理紧凑字符串格式
            observed = self._parse_observation(observations)
            generated = structure.get_top_view()
            # 检查尺寸匹配
            if generated.shape != observed.shape:
                return False
            # 检查内容一致性
            if not np.array_equal(generated, observed):
                return False
        elif isinstance(observations, list):
            # 处理观察列表格式（支持多个观察）
            for obs in observations:
                # 从不同格式中提取观察数据和视图类型
                if isinstance(obs, dict):
                    # 字典格式：包含视图类型和观察数据
                    view_type = obs.get('view_type', 'top')  # 默认为顶视图
                    observed = np.array(obs['observation'])
                else:
                    # 其他格式：直接解析数据，假定为顶视图
                    observed = self._parse_observation(obs)
                    view_type = 'top'
                
                # 根据视图类型获取结构的对应视图
                if view_type == 'top':
                    generated = structure.get_top_view()
                else:
                    # 暂不支持其他视图类型
                    return False
                
                # 验证视图匹配
                # 1. 检查尺寸
                if generated.shape != observed.shape:
                    return False
                # 2. 检查内容
                if not np.array_equal(generated, observed):
                    return False
        else:
            # 处理单个观察（非字符串非列表格式）
            observed = self._parse_observation(observations)
            generated = structure.get_top_view()
            # 验证尺寸匹配
            if generated.shape != observed.shape:
                return False
            if not np.array_equal(generated, observed):
                return False
        
        # Also validate physical support (blocks must have support from below)
        for z in range(1, len(structure.layers)):
            current = structure.layers[z]
            below = structure.layers[z-1]
            # Every block in current layer must have at least one block below it
            for r in range(current.shape[0]):
                for c in range(current.shape[1]):
                    if current[r, c] == 1 and below[r, c] != 1:
                        return False
        
        return True
    
    def _classify_error(self, error_message: str) -> str:
        """
        对错误信息进行分类，识别不同类型的错误
        
        参数:
            error_message: 错误信息字符串
            
        返回:
            str: 错误类型的标识符
            
        错误类型包括：
        1. 解析错误：
           - json_parse_error：JSON解析错误
           
        2. API限制错误：
           - rate_limit：常规速率限制
           - rate_limit_429：HTTP 429状态码的速率限制
           
        3. 认证和授权错误：
           - auth_error：认证错误（401）
           - forbidden_error：禁止访问（403）
           
        4. 服务器错误：
           - server_error_500：服务器内部错误
           - bad_gateway_502：网关错误
           - service_unavailable_503：服务不可用
           
        5. 其他错误：
           - timeout：请求超时
           - not_found_error：资源未找到（404）
           - connection：连接相关错误
        """
        # 解析错误
        if "Expecting value" in error_message:
            match = re.search(r'line (\d+) column (\d+)', error_message)
            if match:
                return f"json_parse_error (line {match.group(1)}, col {match.group(2)})"
            return "json_parse_error"
        # API限制错误
        elif "Rate limit" in error_message.lower() or "rate_limit" in error_message.lower():
            return "rate_limit"
        # 超时错误
        elif "timeout" in error_message.lower():
            return "timeout"
        # 认证错误
        elif "401" in error_message or "unauthorized" in error_message.lower():
            return "auth_error"
        # 授权错误
        elif "403" in error_message or "forbidden" in error_message.lower():
            return "forbidden_error"
        # 资源未找到
        elif "404" in error_message:
            return "not_found_error"
        # 速率限制（HTTP 429）
        elif "429" in error_message:
            return "rate_limit_429"
        # 服务器内部错误
        elif "500" in error_message or "internal server error" in error_message.lower():
            return "server_error_500"
        # 网关错误
        elif "502" in error_message or "bad gateway" in error_message.lower():
            return "bad_gateway_502"
        # 服务不可用
        elif "503" in error_message or "service unavailable" in error_message.lower():
            return "service_unavailable_503"
        # 连接错误
        elif "connection" in error_message.lower():
            return "connection_error"
        elif "JSONDecodeError" in error_message:
            return "json_decode_error"
        else:
            match = re.search(r'\b(\d{3})\b', error_message)
            if match:
                return f"http_error_{match.group(1)}"
            return "unknown_error"
    
    def parse_llm_response(self, response: str) -> Optional[Structure3D]:
        """
        解析LLM的响应文本，提取3D结构信息
        
        参数:
            response: LLM返回的响应文本，应包含结构描述
            
        返回:
            Optional[Structure3D]: 解析成功返回Structure3D对象，失败返回None
            
        解析流程：
        1. 预处理：
           - 验证输入类型
           - 分割响应文本为行
           
        2. 定位结构描述：
           - 主要标记："Structure:"
           - 备选标记："Layer 1:"
           
        3. 解析结构：
           - 按层解析
           - 验证层序
           - 处理数值数据
           
        处理细节：
        - 支持带解释文本的响应
        - 处理不同的格式变体
        - 验证数据有效性
        """
        # 输入类型验证
        if not isinstance(response, str):
            return None
        
        try:
            # 预处理响应文本
            lines = response.strip().split('\n')
            
            # 查找结构描述的起始位置
            # 首先寻找 "Structure:" 标记
            structure_start = -1
            for i, line in enumerate(lines):
                if 'Structure:' in line:
                    structure_start = i
                    break
            
            # 如果没找到 "Structure:"，尝试寻找 "Layer 1:"
            if structure_start == -1:
                for i, line in enumerate(lines):
                    # 严格匹配：必须以"Layer 1:"开头
                    if line.strip().startswith('Layer 1:'):
                        structure_start = i
                        break
            
            if structure_start == -1:
                return None
            
            # 初始化层数据结构
            layers = []          # 存储所有层
            current_layer = []   # 当前正在处理的层
            in_layer = False     # 是否在处理层数据中
            layer_num = 0        # 当前层号
            
            # 逐行解析结构描述
            for line in lines[structure_start:]:
                line = line.strip()
                
                # 跳过无关行：
                # - 空行
                # - 注释行（以Note:开头）
                # - 推理说明行（以Reasoning:开头）
                # - 解释行（以Explanation:开头）
                if not line or line.startswith('Note:') or line.startswith('Reasoning:') or line.startswith('Explanation:'):
                    continue
                
                # 检查层标记（例如 "Layer 1:", "Layer 2:"）
                if line.startswith('Layer '):
                    # 提取层号，确保正确的层序
                    match = re.match(r'Layer\s+(\d+)', line)
                    if match:
                        new_layer_num = int(match.group(1))
                        # 只处理符合预期序号的层：
                        # - 要么是下一层（layer_num + 1）
                        # - 要么是第一层（1且当前是0）
                        if new_layer_num == layer_num + 1 or (new_layer_num == 1 and layer_num == 0):
                            # 如果当前层有数据，保存它
                            if current_layer:
                                layers.append(current_layer)
                                current_layer = []
                            in_layer = True
                            layer_num = new_layer_num
                        else:
                            # Stop if we encounter an out-of-order layer
                            break
                elif in_layer and line:
                    # Stop parsing if we hit reasoning text after structure
                    reasoning_indicators = ['therefore', 'because', 'since', 'thus', 'hence', 
                                          'reasoning:', 'explanation:', 'note:', 'this means',
                                          'this structure', 'the structure', 'i chose', 'i created']
                    if any(indicator in line.lower() for indicator in reasoning_indicators):
                        # We've likely hit reasoning text, stop parsing
                        break
                    
                    # Try to parse row - handle multiple formats
                    try:
                        # Skip lines that are clearly not data rows
                        if len(line) > 100:  # Likely explanation text
                            continue
                        
                        # Handle different separator formats
                        if ',' in line:
                            # Comma-separated: "1,0,1,0,0,0,0,0,0" or "1, 0, 1, 0"
                            parts = [x.strip() for x in line.split(',')]
                        elif '|' in line:
                            # Pipe-separated: "1|0|1|0|0|0|0|0|0"
                            parts = [x.strip() for x in line.split('|')]
                        elif any(c in line for c in ['[', ']']):
                            # List format: "[1 0 1 0 0 0 0 0 0]" or "[1, 0, 1, 0]"
                            line = line.strip('[]')
                            if ',' in line:
                                parts = [x.strip() for x in line.split(',')]
                            else:
                                parts = line.split()
                        else:
                            # Space-separated (original format): "1 0 1 0 0 0 0 0 0"
                            parts = line.split()
                        
                        # Convert to integers - must all be 0 or 1
                        row = []
                        for x in parts:
                            if x.strip():
                                val = int(x)
                                if val not in [0, 1]:
                                    # Not a binary value, skip this line
                                    break
                                row.append(val)
                        
                        if row and len(row) > 0:  # Valid non-empty row
                            current_layer.append(row)
                    except:
                        # If parsing fails, skip this line
                        pass
            
            # Don't forget last layer
            if current_layer:
                layers.append(current_layer)
            
            if layers:
                return Structure3D(layers)
            
        except Exception as e:
            print(f"Error parsing response: {e}")
        
        return None

    def build_repair_prompt(self, observations, bad_structure: Structure3D, error_reasons: str) -> str:
        """
        Build a short repair prompt that instructs the LLM to fix the provided structure.
        Returns a prompt string.
        """
        obs_text = ''
        if isinstance(observations, str):
            obs_arr = self._parse_observation(observations)
            obs_text = '\n'.join(' '.join(str(x) for x in row) for row in obs_arr)
        elif isinstance(observations, list):
            # use first observation for context
            obs_arr = self._parse_observation(observations[0])
            obs_text = '\n'.join(' '.join(str(x) for x in row) for row in obs_arr)
        else:
            obs_arr = self._parse_observation(observations)
            obs_text = '\n'.join(' '.join(str(x) for x in row) for row in obs_arr)

        prompt = f"""
The structure you returned has the following problem(s): {error_reasons}

Observation (Top view):
{obs_text}

Here is your structure (layers bottom to top):
{bad_structure.to_string()}

Please FIX ONLY the structural issues listed above and return the corrected structure in the exact same format (Layer 1:, then rows, etc.). Do NOT add explanations except an optional single-line 'notes' at the end. If you cannot fix, return 'I cannot fix'.
"""
        return prompt
    
    def evaluate_single_observation_set(
        self,
        llm: LLMInterface,
        observation_set: Dict,
        n_queries: int = 10,
        verbose: bool = True,
        max_retries: int = 3
    ) -> Dict:
        """Evaluate LLM on a single observation set with enhanced tracking."""
        
        # Get observations and ground truth structures
        observations = observation_set.get('observation', observation_set.get('observations', []))
        ground_truth_structures = observation_set.get('ground_truth_structures', [])
        
        # Get ground truth hashes for checking recovery
        gt_hashes = set()
        for gt in ground_truth_structures:
            # Parse layers from compact string format
            if 'layers' in gt and isinstance(gt['layers'][0], str):
                # Compact string format
                layers = []
                grid_size = int(len(gt['layers'][0]) ** 0.5)
                for layer_str in gt['layers']:
                    layer = []
                    for i in range(grid_size):
                        row = [int(layer_str[i * grid_size + j]) for j in range(grid_size)]
                        layer.append(row)
                    layers.append(layer)
                struct = Structure3D(layers)
                # Normalize ground truth structure (get_hash already normalizes internally)
                gt_hashes.add(struct.get_hash())
            else:
                # Old nested list format
                struct = Structure3D(gt['layers'])
                # Normalize ground truth structure (get_hash already normalizes internally)
                gt_hashes.add(struct.get_hash())
        
        # Track results
        all_hypotheses = []
        valid_hypotheses = []
        unique_hashes = set()
        unique_structures = []
        parse_success_count = 0
        prior_structures = []  # Track structures to pass as history
        
        # Token and cost tracking
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_cost = 0.0
        
        # Error tracking
        errors = []
        error_counts = {}
        
        # Two-phase generation: exploit/explore counts and temperatures derived from cross-sample adaptive policy
        # final_temp is computed from n_queries and recent sample summaries (no history is injected into prompt)
        final_temp = self.get_final_temperature(n_queries)
        # exploit ratio inversely related to temperature (higher temp -> more exploration)
        exploit_ratio = max(0.15, min(0.85, 1.0 - final_temp))
        exploit_n = max(1, int(round(n_queries * exploit_ratio)))
        explore_n = max(0, n_queries - exploit_n)

        # per-phase temperatures (exploit lower, explore higher) derived from final_temp
        exploit_temp = max(self.T_min, final_temp * 0.6)
        explore_temp = min(self.T_max, final_temp * 1.2)

        def do_query_once(prompt_text, attempt_idx=0):
            """Helper to run one LLM query and track usage."""
            nonlocal total_prompt_tokens, total_completion_tokens, total_tokens, total_cost
            try:
                if hasattr(llm, 'query_with_usage'):
                    res = llm.query_with_usage(prompt_text)
                    resp_text = res.get('response')
                    usage = res.get('usage', {})
                    total_prompt_tokens += usage.get('prompt_tokens', 0)
                    total_completion_tokens += usage.get('completion_tokens', 0)
                    total_tokens += usage.get('total_tokens', 0)
                    total_cost += res.get('cost', 0.0)
                else:
                    resp_text = llm.query(prompt_text)
                return resp_text
            except Exception as e:
                return f"Error querying LLM: {str(e)}"

        # Phase 1: Exploit (set exploit temperature)
        old_temp = getattr(llm, 'temperature', None)
        try:
            if hasattr(llm, 'temperature'):
                llm.temperature = float(exploit_temp)
                if verbose:
                    print(f"  [adaptive] final_temp={final_temp:.3f}, exploit_temp={exploit_temp:.3f}, exploit_n={exploit_n}, explore_n={explore_n}")
        except Exception:
            pass

        for i in range(exploit_n):
            prompt = self.create_prompt(observations, prior_structures=unique_structures)
            structure = None
            query_error = None

            for attempt in range(max_retries):
                response = do_query_once(prompt, attempt)
                if response and isinstance(response, str) and response.startswith("Error querying"):
                    query_error = {
                        'phase': 'exploit',
                        'query_index': i,
                        'attempt': attempt + 1,
                        'error_message': response,
                        'error_type': self._classify_error(response)
                    }
                    et = query_error['error_type']
                    error_counts[et] = error_counts.get(et, 0) + 1
                    continue

                structure = self.parse_llm_response(response)
                if structure:
                    structure = structure.normalize()
                    parse_success_count += 1
                    # If parsed but invalid, attempt repair once
                    if not self.validate_structure_matches_observations(structure, observations):
                        err_reason = 'violates observation/physics constraints'
                        repair_prompt = self.build_repair_prompt(observations, structure, err_reason)
                        repair_resp = do_query_once(repair_prompt)
                        repaired = self.parse_llm_response(repair_resp)
                        if repaired and self.validate_structure_matches_observations(repaired, observations):
                            structure = repaired.normalize()
                        else:
                            # keep original parsed structure (may still be invalid)
                            pass
                    break

            if not structure and query_error:
                errors.append(query_error)

            if structure:
                all_hypotheses.append(structure)
                s_hash = structure.get_hash()
                if s_hash not in unique_hashes:
                    unique_hashes.add(s_hash)
                    unique_structures.append(structure)
                    prior_structures = unique_structures[-10:] if len(unique_structures) > 10 else unique_structures.copy()
                if self.validate_structure_matches_observations(structure, observations):
                    valid_hypotheses.append(structure)

        # Phase 2: Explore (set explore temperature)
        try:
            if hasattr(llm, 'temperature'):
                llm.temperature = float(explore_temp)
        except Exception:
            pass

        for i in range(explore_n):
            prompt = self.create_prompt(observations, prior_structures=unique_structures)
            structure = None
            query_error = None

            for attempt in range(max_retries):
                response = do_query_once(prompt, attempt)
                if response and isinstance(response, str) and response.startswith("Error querying"):
                    query_error = {
                        'phase': 'explore',
                        'query_index': i,
                        'attempt': attempt + 1,
                        'error_message': response,
                        'error_type': self._classify_error(response)
                    }
                    et = query_error['error_type']
                    error_counts[et] = error_counts.get(et, 0) + 1
                    continue

                structure = self.parse_llm_response(response)
                if structure:
                    structure = structure.normalize()
                    parse_success_count += 1
                    # For explore, allow one repair attempt but be more tolerant
                    if not self.validate_structure_matches_observations(structure, observations):
                        err_reason = 'violates observation/physics constraints'
                        repair_prompt = self.build_repair_prompt(observations, structure, err_reason)
                        repair_resp = do_query_once(repair_prompt)
                        repaired = self.parse_llm_response(repair_resp)
                        if repaired and self.validate_structure_matches_observations(repaired, observations):
                            structure = repaired.normalize()
                    break

            if not structure and query_error:
                errors.append(query_error)

            if structure:
                all_hypotheses.append(structure)
                s_hash = structure.get_hash()
                if s_hash not in unique_hashes:
                    unique_hashes.add(s_hash)
                    unique_structures.append(structure)
                    prior_structures = unique_structures[-10:] if len(unique_structures) > 10 else unique_structures.copy()
                if self.validate_structure_matches_observations(structure, observations):
                    valid_hypotheses.append(structure)

        # restore temperature
        try:
            if hasattr(llm, 'temperature') and old_temp is not None:
                llm.temperature = old_temp
        except Exception:
            pass
        
        # Calculate metrics
        parse_success_rate = parse_success_count / n_queries if n_queries > 0 else 0
        valid_rate = len(valid_hypotheses) / n_queries if n_queries > 0 else 0
        novelty_rate = len(unique_structures) / n_queries if n_queries > 0 else 0
        
        # Check recovery (among valid structures)
        recovered_gts = set()
        for struct in valid_hypotheses:
            s_hash = struct.get_hash()
            if s_hash in gt_hashes:
                recovered_gts.add(s_hash)
        
        recovery_rate = len(recovered_gts) / len(gt_hashes) if gt_hashes else 0
        
        # Get observation set ID
        obs_id = observation_set.get('observation_id', observation_set.get('observation_set_id', 'unknown'))
        n_obs = 1 if isinstance(observations, str) else len(observations)
        # Update cross-sample summary (compact) for next-sample temperature adjustment
        try:
            summary = {
                'valid_rate': valid_rate,
                'novelty_rate': novelty_rate,
                'recovery_rate': recovery_rate,
                'n_queries': n_queries,
                'temp_used': float(final_temp) if 'final_temp' in locals() else (self.last_temp or self.temp0),
                'seen_hashes': list(unique_hashes)
            }
            # store compact summary without adding it to any prompt
            self.update_sample_summary(summary)
        except Exception:
            pass

        return {
            'observation_set_id': obs_id,
            'n_observations': n_obs,
            'n_ground_truths': len(ground_truth_structures),
            'n_queries': n_queries,
            'n_valid': len(valid_hypotheses),
            'n_unique': len(unique_structures),
            'n_recovered_gts': len(recovered_gts),
            'parse_success_count': parse_success_count,
            'parse_success_rate': parse_success_rate,
            'valid_rate': valid_rate,
            'novelty_rate': novelty_rate,
            'recovery_rate': recovery_rate,
            'token_usage': {
                'prompt_tokens': total_prompt_tokens,
                'completion_tokens': total_completion_tokens,
                'total_tokens': total_tokens
            },
            'cost': total_cost,
            'errors': errors,
            'error_summary': {
                'total_errors': len(errors),
                'error_types': error_counts
            },
            'all_hypotheses': [h.to_string() for h in all_hypotheses],
            'unique_structures': [s.to_string() for s in unique_structures]
        }
    
    def run_benchmark(
        self,
        llm: LLMInterface,
        n_samples: int = 10,
        n_queries_per_sample: Optional[int] = None,
        query_multiplier: float = 2.0,
        observation_type: str = "top",
        seed: Optional[int] = None,
        verbose: bool = True,
        checkpoint_dir: str = "checkpoints",
        run_id: Optional[str] = None,
        max_retries: int = 3
    ) -> Dict:
        """Run enhanced benchmark with comprehensive tracking.
        
        Args:
            llm: LLM interface to use
            n_samples: Number of observation sets to sample
            n_queries_per_sample: Fixed number of queries per observation set (if None, uses query_multiplier)
            query_multiplier: Multiplier for n_gt to determine queries (default 2.0)
            observation_type: Type of observations to use
            seed: Random seed
            verbose: Print progress
            checkpoint_dir: Directory to save checkpoints
            run_id: Run identifier for checkpoint
            max_retries: Maximum retries per query
        
        Returns:
            Dictionary with complete benchmark results including statistics, token usage, and costs
        """
        
        # Create checkpoint directory
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Generate run ID and checkpoint file
        if not run_id:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_llm_name = llm.get_name().replace('/', '_').replace('(', '_').replace(')', '_').replace(' ', '_')
        checkpoint_file = checkpoint_path / f"checkpoint_3d_{safe_llm_name}_{run_id}.json"
        
        print(f"\nRunning Enhanced 3D Structure Benchmark")
        print(f"LLM: {llm.get_name()}")
        print(f"Sampling {n_samples} observation sets")
        if n_queries_per_sample is not None:
            print(f"Queries per sample: {n_queries_per_sample} (fixed)")
        else:
            print(f"Queries per sample: {query_multiplier}x number of ground truths (adaptive)")
        print(f"Max retries: {max_retries}")
        print(f"Checkpoint file: {checkpoint_file}")
        print("-" * 50)
        
        # Sample observation sets
        sampled_sets = self.sample_observation_sets(n_samples, observation_type, seed)
        
        # Initialize results tracking
        all_results = []
        valid_rates = []
        novelty_rates = []
        recovery_rates = []
        parse_success_rates = []
        
        # Token and cost tracking
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_cost = 0.0
        
        # Error tracking
        all_errors = []
        total_error_counts = {}
        
        # Load existing checkpoint if it exists
        start_idx = 0
        if checkpoint_file.exists():
            try:
                with open(checkpoint_file, 'r') as f:
                    checkpoint_data = json.load(f)
                    all_results = checkpoint_data.get('results', [])
                    start_idx = len(all_results)
                    
                    # Restore token/cost data
                    if 'total_token_usage' in checkpoint_data:
                        total_prompt_tokens = checkpoint_data['total_token_usage'].get('prompt_tokens', 0)
                        total_completion_tokens = checkpoint_data['total_token_usage'].get('completion_tokens', 0)
                        total_tokens = checkpoint_data['total_token_usage'].get('total_tokens', 0)
                    if 'total_cost' in checkpoint_data:
                        total_cost = checkpoint_data['total_cost']
                    
                    # Restore error data
                    all_errors = checkpoint_data.get('all_errors', [])
                    total_error_counts = checkpoint_data.get('total_error_counts', {})
                    
                    print(f"Resuming from checkpoint: {start_idx}/{n_samples} completed")
                    
                    # Recalculate rates from checkpoint
                    for result in all_results:
                        valid_rates.append(result['valid_rate'])
                        novelty_rates.append(result['novelty_rate'])
                        recovery_rates.append(result['recovery_rate'])
                        parse_success_rates.append(result.get('parse_success_rate', 1.0))
            except Exception as e:
                print(f"Warning: Failed to load checkpoint: {e}")
                print("Starting from beginning...")
        
        # Process each sampled observation set※
        for idx in range(start_idx, len(sampled_sets)):
            obs_set = sampled_sets[idx]
            #冗余的
            if verbose:
                print(f"\nSample {idx + 1}/{n_samples}")
                # Get observation set info
                obs_id = obs_set.get('observation_id', obs_set.get('observation_set_id', 'unknown'))
                n_obs = 1 if 'observation' in obs_set and isinstance(obs_set['observation'], str) else obs_set.get('n_observations', 1)
                n_gts = obs_set.get('n_compatible_structures', 0)
                
                print(f"  ID: {obs_id}")
                print(f"  Observations: {n_obs}")
                print(f"  Compatible structures: {n_gts}")
            
            try:
                # Determine number of queries
                if n_queries_per_sample is not None:
                    n_queries = n_queries_per_sample
                else:
                    n_gt = obs_set.get('n_compatible_structures', 1)
                    n_queries = max(1, int(n_gt * query_multiplier))
                    if verbose:
                        print(f"  Using {n_queries} queries ({query_multiplier}x {n_gt} ground truths)")
                
                # Evaluate
                result = self.evaluate_single_observation_set(
                    llm, obs_set, n_queries, verbose=False, max_retries=max_retries
                )
                
                all_results.append(result)
            
                valid_rates.append(result['valid_rate'])
                novelty_rates.append(result['novelty_rate'])
                recovery_rates.append(result['recovery_rate'])
                parse_success_rates.append(result.get('parse_success_rate', 1.0))
                
                # Aggregate token usage and costs
                if 'token_usage' in result:
                    total_prompt_tokens += result['token_usage']['prompt_tokens']
                    total_completion_tokens += result['token_usage']['completion_tokens']
                    total_tokens += result['token_usage']['total_tokens']
                if 'cost' in result:
                    total_cost += result['cost']
                
                # Aggregate errors
                if 'errors' in result and result['errors']:
                    all_errors.extend(result['errors'])
                    # Update error type counts
                    if 'error_summary' in result:
                        for error_type, count in result['error_summary']['error_types'].items():
                            total_error_counts[error_type] = total_error_counts.get(error_type, 0) + count
                
                if verbose:
                    print(f"  Parse success rate: {result.get('parse_success_rate', 1.0):.2%}")
                    print(f"  Valid rate: {result['valid_rate']:.2%}")
                    print(f"  Novelty rate: {result['novelty_rate']:.2%}")
                    print(f"  Recovery rate: {result['recovery_rate']:.2%}")
                    if result.get('cost', 0) > 0:
                        print(f"  Cost: ${result['cost']:.6f}")
                
                # Save checkpoint
                checkpoint_data = {
                    'run_id': run_id,
                    'llm_name': llm.get_name(),
                    'n_samples': n_samples,
                    'n_queries_per_sample': n_queries_per_sample,
                    'query_multiplier': query_multiplier if n_queries_per_sample is None else None,
                    'seed': seed,
                    'timestamp': datetime.now().isoformat(),
                    'results': all_results,
                    'total_token_usage': {
                        'prompt_tokens': total_prompt_tokens,
                        'completion_tokens': total_completion_tokens,
                        'total_tokens': total_tokens
                    },
                    'total_cost': total_cost,
                    'all_errors': all_errors,
                    'total_error_counts': total_error_counts
                }
                
                with open(checkpoint_file, 'w') as f:
                    json.dump(checkpoint_data, f, indent=2)
                    
            except Exception as e:
                print(f"  Error processing sample {idx + 1}: {str(e)}")
                traceback.print_exc()
                continue
        
        # Calculate statistics
        def calculate_stats(rates):
            if not rates:
                return {'mean': 0, 'std': 0, 'var': 0, 'min': 0, 'max': 0}
            return {
                'mean': np.mean(rates),
                'std': np.std(rates),
                'var': np.var(rates),
                'min': np.min(rates),
                'max': np.max(rates)
            }
        
        # Calculate p-values (one-sample t-test against null hypothesis of 0)
        def calculate_p_value(rates):
            if not rates or len(rates) < 2:
                return None
            t_stat, p_val = stats.ttest_1samp(rates, 0)
            return p_val
        
        # Compile final results
        final_results = {
            'run_id': run_id,
            'llm_name': llm.get_name(),
            'n_samples': len(all_results),
            'n_queries_per_sample': n_queries_per_sample,
            'query_multiplier': query_multiplier if n_queries_per_sample is None else None,
            'query_mode': 'fixed' if n_queries_per_sample is not None else f'adaptive_{query_multiplier}x',
            'seed': seed,
            'timestamp': datetime.now().isoformat(),
            'metadata': self.metadata,
            'statistics': {
                'parse_success_rate': {
                    **calculate_stats(parse_success_rates),
                    'p_value': calculate_p_value(parse_success_rates)
                },
                'valid_rate': {
                    **calculate_stats(valid_rates),
                    'p_value': calculate_p_value(valid_rates)
                },
                'novelty_rate': {
                    **calculate_stats(novelty_rates),
                    'p_value': calculate_p_value(novelty_rates)
                },
                'recovery_rate': {
                    **calculate_stats(recovery_rates),
                    'p_value': calculate_p_value(recovery_rates)
                }
            },
            'token_usage': {
                'prompt_tokens': total_prompt_tokens,
                'completion_tokens': total_completion_tokens,
                'total_tokens': total_tokens,
                'avg_tokens_per_sample': total_tokens / len(all_results) if all_results else 0,
                'avg_tokens_per_query': total_tokens / (len(all_results) * (n_queries_per_sample or 1)) if all_results else 0
            },
            'cost': {
                'total_cost': total_cost,
                'avg_cost_per_sample': total_cost / len(all_results) if all_results else 0,
                'avg_cost_per_query': total_cost / (len(all_results) * (n_queries_per_sample or 1)) if all_results else 0
            },
            'error_summary': {
                'total_errors': len(all_errors),
                'error_types': total_error_counts,
                'error_rate': len(all_errors) / (len(all_results) * (n_queries_per_sample or 1)) if all_results else 0
            },
            'per_sample_results': all_results
        }
        
        # Print comprehensive summary
        print("\n" + "=" * 60)
        print("ENHANCED 3D BENCHMARK RESULTS SUMMARY")
        print("=" * 60)
        print(f"Samples evaluated: {len(all_results)}/{n_samples}")
        
        for metric_name, metric_key in [('Parse Success Rate', 'parse_success_rate'),
                                        ('Valid Rate', 'valid_rate'), 
                                        ('Novelty Rate', 'novelty_rate'), 
                                        ('Recovery Rate', 'recovery_rate')]:
            stats_dict = final_results['statistics'][metric_key]
            print(f"\n{metric_name}:")
            print(f"  Mean ± Std: {stats_dict['mean']:.3f} ± {stats_dict['std']:.3f}")
            print(f"  Variance: {stats_dict['var']:.3f}")
            print(f"  Range: [{stats_dict['min']:.3f}, {stats_dict['max']:.3f}]")
            if stats_dict['p_value'] is not None:
                print(f"  p-value: {stats_dict['p_value']:.4f}")
        
        print(f"\nToken Usage:")
        print(f"  Total tokens: {total_tokens:,}")
        print(f"  Prompt tokens: {total_prompt_tokens:,}")
        print(f"  Completion tokens: {total_completion_tokens:,}")
        print(f"  Avg tokens/sample: {final_results['token_usage']['avg_tokens_per_sample']:.1f}")
        print(f"  Avg tokens/query: {final_results['token_usage']['avg_tokens_per_query']:.1f}")
        
        print(f"\nCost:")
        print(f"  Total cost: ${total_cost:.4f}")
        print(f"  Avg cost/sample: ${final_results['cost']['avg_cost_per_sample']:.4f}")
        print(f"  Avg cost/query: ${final_results['cost']['avg_cost_per_query']:.6f}")
        
        if all_errors:
            print(f"\nErrors:")
            print(f"  Total errors: {len(all_errors)}")
            print(f"  Error rate: {final_results['error_summary']['error_rate']:.2%}")
            if total_error_counts:
                print(f"  Error types:")
                for error_type, count in sorted(total_error_counts.items(), key=lambda x: x[1], reverse=True):
                    print(f"    - {error_type}: {count}")
        
        print("=" * 60)
        
        return final_results


def setup_llm(llm_type: str, **kwargs) -> LLMInterface:
    """Set up LLM interface based on type."""
    if llm_type == "openai":
        api_key = kwargs.get('api_key') or os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key required")
        
        return OpenAILLM(
            model=kwargs.get('model', 'gpt-4'),
            api_key=api_key,
            temperature=kwargs.get('temperature', 0.7)
        )
    
    elif llm_type == "anthropic":
        api_key = kwargs.get('api_key') or os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("Anthropic API key required")
        
        return AnthropicLLM(
            model=kwargs.get('model', 'claude-3-opus-20240229'),
            api_key=api_key,
            temperature=kwargs.get('temperature', 0.7)
        )
    
    elif llm_type == "openrouter":
        api_key = kwargs.get('api_key') or os.environ.get('OPENROUTER_API_KEY')
        if not api_key:
            raise ValueError("OpenRouter API key required")
        
        return OpenRouterLLM(
            model=kwargs.get('model', 'anthropic/claude-3.5-sonnet'),
            api_key=api_key,
            temperature=kwargs.get('temperature', 0.7)
        )
    
    else:
        raise ValueError(f"Unknown LLM type: {llm_type}")


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Run enhanced 3D structure discovery benchmark with comprehensive tracking\n\n"
                    "Features:\n"
                    "- Token usage and cost tracking\n"
                    "- Checkpoint mechanism for resuming\n"
                    "- Enhanced error handling\n"
                    "- Statistical analysis of results\n"
                    "- Adaptive query count based on ground truths",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Path to complete 3D dataset JSON file")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--n-samples", type=int, default=10, help="Number of observation sets to sample")
    parser.add_argument("--n-queries", type=int, default=None, help="Fixed number of queries per observation set (if not set, uses adaptive)")
    parser.add_argument("--query-multiplier", type=float, default=1.0, help="Multiplier for adaptive queries (n_queries = n_gt * multiplier)")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum retries per query")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling")
    parser.add_argument("--observation-type", type=str, default="top", choices=["top"], help="Type of observation sets to use (only top view supported)")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory for checkpoints")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--verbose", action="store_true", default=True, help="Verbose output")
    parser.add_argument("--quiet", action="store_true", help="Disable verbose output")
    
    args = parser.parse_args()
    
    # Handle verbose/quiet flags
    if args.quiet:
        args.verbose = False
    
    # Load configuration
    config = load_config(args.config)
    llm_type = config.get('llm', {}).get('type', 'openrouter')
    
    model = config.get('llm', {}).get('models', {}).get(llm_type)
    if not model:
        default_models = {
            'openrouter': 'openai/gpt-3.5-turbo',
            'openai': 'gpt-4',
            'anthropic': 'claude-3-opus-20240229'
        }
        model = default_models.get(llm_type)
    
    api_key = config.get('llm', {}).get('api_keys', {}).get(llm_type)
    if not api_key:
        env_vars = {
            'openai': 'OPENAI_API_KEY',
            'anthropic': 'ANTHROPIC_API_KEY',
            'openrouter': 'OPENROUTER_API_KEY'
        }
        if llm_type in env_vars:
            api_key = os.environ.get(env_vars[llm_type])
    
    temperature = config.get('llm', {}).get('temperature', 0.7)
    checkpoint_dir = args.checkpoint_dir or config.get('benchmark', {}).get('checkpoint_dir', 'checkpoints')
    verbose = args.verbose and config.get('benchmark', {}).get('verbose', True)
    run_id = config.get('benchmark', {}).get('run_id', None)
    
    # Generate output filename if not specified
    if args.output is None:
        dataset_name = Path(args.dataset).stem
        model_name = Path(model).stem if model else llm_type
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"results/{dataset_name}_{model_name}_{timestamp}.json"
    
    # Initialize benchmark
    benchmark = Benchmark3D(args.dataset)
    
    # Print configuration
    print("\n" + "=" * 60)
    print("ENHANCED 3D STRUCTURE DISCOVERY BENCHMARK")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"LLM Type: {llm_type}")
    print(f"Model: {model}")
    print(f"Temperature: {temperature}")
    print(f"Samples: {args.n_samples}")
    
    if args.n_queries is not None:
        print(f"Queries per sample: {args.n_queries} (fixed)")
    else:
        print(f"Queries per sample: {args.query_multiplier}x ground truths (adaptive)")
    
    print(f"Max retries: {args.max_retries}")
    print(f"Observation type: {args.observation_type}")
    print(f"Seed: {args.seed}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    # Set up LLM
    llm = setup_llm(
        llm_type,
        model=model,
        api_key=api_key,
        temperature=temperature
    )
    
    # Run benchmark
    results = benchmark.run_benchmark(
        llm=llm,
        n_samples=args.n_samples,
        n_queries_per_sample=args.n_queries,
        query_multiplier=args.query_multiplier,
        observation_type=args.observation_type,
        seed=args.seed,
        verbose=verbose,
        checkpoint_dir=checkpoint_dir,
        run_id=run_id,
        max_retries=args.max_retries
    )
    
    # Save results as JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    # Save key metrics to CSV
    csv_path = output_path.parent / (output_path.stem + '_metrics.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Write header
        writer.writerow(['observation_set_id', 'valid_rate', 'novelty_rate', 'recovery_rate', 
                        'total_tokens', 'total_cost'])
        
        # Write per-sample metrics
        for sample_result in results['per_sample_results']:
            writer.writerow([
                sample_result['observation_set_id'],
                sample_result['valid_rate'],
                sample_result['novelty_rate'],
                sample_result['recovery_rate'],
                sample_result['token_usage']['total_tokens'],
                sample_result['cost']
            ])

        # Write summary row
        writer.writerow(['AVERAGE',
            results['statistics']['valid_rate']['mean'],
            results['statistics']['novelty_rate']['mean'],
            results['statistics']['recovery_rate']['mean'],
            results['token_usage']['avg_tokens_per_sample'],
            results['cost']['avg_cost_per_sample']
        ])
    
    print(f"\nResults saved to:")
    print(f"- JSON: {args.output}")
    print(f"- CSV metrics: {csv_path}")


if __name__ == "__main__":
    main()