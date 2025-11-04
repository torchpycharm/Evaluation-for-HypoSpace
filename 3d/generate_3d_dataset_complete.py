import json
import argparse
import numpy as np
import itertools
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
from datetime import datetime
import hashlib
import random


class Structure3D:
    """
    表示3D结构的类
    包含多个层级的立体结构表示，每层用二维数组表示
    """
    
    def __init__(self, layers: List[np.ndarray]):
        """
        初始化3D结构
        参数:
            layers: 二维numpy数组的列表，每个数组代表一个高度层级
                   1表示有方块，0表示空白
        """
        # 将输入的层转换为整数类型的numpy数组
        self.layers = [np.array(layer, dtype=int) for layer in layers]
        # 记录结构的高度（层数）
        self.height = len(self.layers)
        # 记录结构的形状（如果没有层，则为0,0）
        self.shape = self.layers[0].shape if self.layers else (0, 0)
        # 计算结构的哈希值（用于唯一标识）
        self.hash = self._compute_hash()
        
    def _compute_hash(self) -> str:
        """
        计算结构的哈希值，用于结构的唯一标识
        返回:
            str: 8位的十六进制哈希字符串
        """
        if not self.layers:
            return "empty000"
        # 将所有层堆叠成3D数组以生成稳定的哈希值
        arr = np.stack(self.layers, axis=0).astype(np.uint8)  # (高度, 行, 列)
        h = hashlib.md5()
        # 更新哈希值计算：包含数组数据和形状信息
        h.update(arr.tobytes())
        h.update(np.array(arr.shape, dtype=np.int64).tobytes())
        return h.hexdigest()[:8]
    
    def get_top_view(self) -> np.ndarray:
        """
        获取结构的俯视图（所有层的逻辑或运算结果）
        
        返回:
            np.ndarray: 二维数组表示的俯视图，1表示该位置有方块，0表示空白
        """
        if not self.layers:
            return np.array([])
        
        # 创建与第一层相同大小的零数组
        top_view = np.zeros_like(self.layers[0])
        # 遍历所有层，进行逻辑或运算
        for layer in self.layers:
            top_view = np.logical_or(top_view, layer).astype(int)
        return top_view
    
    
    def to_dict(self) -> Dict:
        """
        将3D结构转换为紧凑的字典表示
        
        返回:
            Dict: 包含结构信息的字典，包括：
                - hash: 结构的唯一标识符
                - height: 结构高度
                - layers: 每层的紧凑字符串表示
        """
        # 将每层转换为紧凑的字符串表示
        layers_compact = []
        for layer in self.layers:
            # Convert each layer to a string of 0s and 1s
            layer_str = ''.join(''.join(str(cell) for cell in row) for row in layer)
            layers_compact.append(layer_str)
        
        return {
            "layers": layers_compact,
            "hash": self.hash
        }


class Observation3D:
    """
    表示3D结构的观察视图
    当前支持从不同角度观察3D结构（目前主要实现顶视图）
    """
    
    def __init__(self, structure: Structure3D, view_type: str = "top"):
        """
        初始化3D结构的观察对象
        
        参数:
            structure: 要观察的3D结构对象
            view_type: 观察类型，目前支持"top"（顶视图）
        """
        self.structure = structure  # 存储3D结构
        self.view_type = view_type  # 存储观察类型
        self.observation = self._get_observation()  # 获取观察结果
        # 生成唯一的观察ID：结构哈希_视图类型
        self.observation_id = f"{structure.hash}_{view_type}"
        
    def _get_observation(self) -> np.ndarray:
        """Get the observation based on view type."""
        if self.view_type == "top":
            return self.structure.get_top_view()
        else:
            raise ValueError(f"Unknown view type: {self.view_type}")
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "observation_id": self.observation_id,
            "structure_hash": self.structure.hash,
            "view_type": self.view_type,
            "observation": self.observation.tolist()
        }


def enumerate_all_structures_by_heights(top_view: np.ndarray, max_height: int = 3) -> List[Structure3D]:
    """
    根据给定的顶视图，枚举所有可能的3D结构
    
    参数:
        top_view: 二维numpy数组(N, N)，值为0/1
                 1表示该位置有方块，0表示空白
        max_height: 结构的最大允许高度
    
    返回:
        List[Structure3D]: 所有可能的3D结构列表
    
    工作原理:
        1. 找出顶视图中所有值为1的位置坐标
        2. 对每个位置，考虑1到max_height的所有可能高度
        3. 生成所有高度组合的笛卡尔积
        4. 根据每种组合生成相应的3D结构
    """
    coords = [(r, c) for r, c in zip(*np.where(top_view == 1))]
    k = len(coords)
    
    structures = []
    
    # For each position with a block, enumerate heights from 1 to max_height
    for heights_combo in itertools.product(range(1, max_height + 1), repeat=k):
        layers = [np.zeros_like(top_view) for _ in range(max_height)]
        
        # Fill layers based on heights
        for (r, c), h in zip(coords, heights_combo):
            for z in range(h):
                layers[z][r, c] = 1
        
        # Create structure (only keep non-empty layers)
        non_empty_layers = []
        for layer in layers:
            if np.any(layer):
                non_empty_layers.append(layer)
            else:
                break  # Stop at first empty layer
        
        if non_empty_layers:
            structures.append(Structure3D(non_empty_layers))
    
    return structures


class Dataset3DGenerator:
    """
    3D结构数据集生成器
    
    用于生成完整的3D结构发现数据集，包括：
    1. 生成所有可能的顶视图
    2. 为每个顶视图生成所有可能的3D结构
    3. 创建观察集合用于基准测试
    """
    
    def __init__(self, grid_size: int = 3, max_blocks: int = 3, max_height: int = 3):
        """
        初始化数据集生成器
        
        参数:
            grid_size: 网格大小，如3表示3x3的网格
            max_blocks: 最大方块数量
            max_height: 结构的最大允许高度
        """
        self.grid_size = grid_size          # 网格大小
        self.max_blocks = max_blocks        # 最大方块数
        self.max_height = max_height        # 最大高度
        self.all_top_views = []             # 存储所有生成的顶视图
        self.all_structures = []            # 存储所有生成的3D结构
        self.observation_sets = []          # 存储生成的观察集合
        
    def generate_all_top_views(self, fixed_blocks: bool = False) -> List[np.ndarray]:
        """
        生成所有可能的顶视图配置
        
        参数:
            fixed_blocks: 是否固定方块数量
                        True: 只生成恰好有max_blocks个方块的视图
                        False: 生成1到max_blocks个方块的所有可能视图
        
        返回:
            List[np.ndarray]: 所有可能顶视图的列表
        
        工作原理:
            1. 根据网格大小计算所有可能的方块位置
            2. 根据方块数量范围生成所有可能的组合
            3. 将每种组合转换为二维数组表示
        """
        top_views = []
        total_cells = self.grid_size * self.grid_size
        
        # Determine the range of blocks to generate
        if fixed_blocks:
            # Generate only with exact number of blocks
            block_range = [self.max_blocks]
        else:
            # Generate from 1 to max_blocks
            block_range = range(1, min(self.max_blocks + 1, total_cells + 1))
        
        # Generate all combinations of positions for blocks
        for num_blocks in block_range:
            for positions in itertools.combinations(range(total_cells), num_blocks):
                top_view = np.zeros((self.grid_size, self.grid_size), dtype=int)
                for pos in positions:
                    row, col = divmod(pos, self.grid_size)
                    top_view[row, col] = 1
                top_views.append(top_view)
        
        self.all_top_views = top_views
        return top_views
    
    def generate_all_structures(self) -> List[Structure3D]:
        """Generate all possible 3D structures from all top views."""
        all_structures = []
        
        for top_view in self.all_top_views:
            structures = enumerate_all_structures_by_heights(top_view, self.max_height)
            all_structures.extend(structures)
        
        self.all_structures = all_structures
        return all_structures
    
    def generate_observation_sets(self) -> List[Dict]:
        """Generate observation sets for benchmark."""
        observation_sets = []
        seen_obs_ids = set()  # Track seen observation IDs to avoid duplicates
        
        # Group structures by their top view
        top_view_groups = {}
        for struct in self.all_structures:
            top_view_key = tuple(struct.get_top_view().flatten())
            if top_view_key not in top_view_groups:
                top_view_groups[top_view_key] = []
            top_view_groups[top_view_key].append(struct)
        
        # Create observation sets with systematic numbering
        obs_counter = {}  # Track counter for each blocks configuration
        
        for top_view_key, structures in top_view_groups.items():
            top_view = np.array(top_view_key).reshape(self.grid_size, self.grid_size)
            
            # Create observation set with just top view
            # Convert top view to compact string format
            top_view_str = ''.join(''.join(str(cell) for cell in row) for row in top_view)
            
            # Generate systematic ID
            num_blocks = int(np.sum(top_view))
            key = f"b{num_blocks}"
            if key not in obs_counter:
                obs_counter[key] = 0
            obs_counter[key] += 1
            
            obs_set = {
                "observation_id": f"g{self.grid_size}_h{self.max_height}_b{num_blocks}_{obs_counter[key]:03d}",
                "observation": top_view_str,  # Compact string representation
                "ground_truth_structures": [s.to_dict() for s in structures],
                "n_compatible_structures": len(structures)
            }
            if obs_set["observation_id"] not in seen_obs_ids:
                observation_sets.append(obs_set)
                seen_obs_ids.add(obs_set["observation_id"])
        
        self.observation_sets = observation_sets
        return observation_sets
    
    def save_dataset(self, output_path: str):
        """Save complete dataset to JSON file."""
        dataset = {
            "metadata": {
                "grid_size": self.grid_size,
                "max_blocks": self.max_blocks,
                "max_height": self.max_height,
                "n_observation_sets": len(self.observation_sets),
                "generated_at": datetime.now().isoformat()
            },
            "observation_sets": self.observation_sets
        }
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            # Use indent for human-readable formatting
            json.dump(dataset, f, indent=2)
        
        # Calculate file size
        file_size = output_path.stat().st_size
        size_kb = file_size / 1024
        
        print(f"Dataset saved to: {output_path}")
        print(f"  - Top views: {len(self.all_top_views)}")
        print(f"  - Total structures: {len(self.all_structures)}")
        print(f"  - Observation sets: {len(self.observation_sets)}")
        print(f"  - File size: {size_kb:.2f} KB")


def main():
    """
    主函数：处理命令行参数并生成3D结构数据集
    
    命令行参数:
        --grid-size: 网格大小，默认为3x3
        --max-blocks: 最大方块数（使用--fixed时表示精确数量）
        --fixed: 是否固定方块数量
        --max-height: 结构最大高度
        --output: 输出文件路径
        --seed: 随机种子
    
    使用示例:
        python generate_3d_dataset_complete.py --grid-size 3 --max-blocks 1 --fixed --max-height 3
    
    工作流程:
        1. 解析命令行参数
        2. 设置随机种子确保可重复性
        3. 创建数据集生成器
        4. 生成所有可能的顶视图
        5. 生成所有可能的3D结构
        6. 保存数据集到指定文件
    """
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="生成完整的3D结构数据集")
    parser.add_argument("--grid-size", type=int, default=3,
                       help="Size of the grid (NxN)")
    parser.add_argument("--max-blocks", type=int, default=3,
                       help="Maximum number of blocks in top view (or exact number if --fixed is used)")
    parser.add_argument("--fixed", action="store_true",
                       help="If set, generate only structures with exactly max-blocks blocks (not 1 to max-blocks)")
    parser.add_argument("--max-height", type=int, default=3,
                       help="Maximum height of structures")
    parser.add_argument("--output", type=str, default="datasets/3d_complete.json",
                       help="Output file path")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Create generator
    generator = Dataset3DGenerator(
        grid_size=args.grid_size,
        max_blocks=args.max_blocks,
        max_height=args.max_height
    )
    
    # Generate dataset
    if args.fixed:
        print(f"Generating all top views for {args.grid_size}x{args.grid_size} grid with EXACTLY {args.max_blocks} blocks...")
    else:
        print(f"Generating all top views for {args.grid_size}x{args.grid_size} grid with 1 to {args.max_blocks} blocks...")
    generator.generate_all_top_views(fixed_blocks=args.fixed)
    
    print("Generating all 3D structures...")
    generator.generate_all_structures()
    
    print("Creating observation sets...")
    generator.generate_observation_sets()
    
    # Save dataset
    generator.save_dataset(args.output)


if __name__ == "__main__":
    main()