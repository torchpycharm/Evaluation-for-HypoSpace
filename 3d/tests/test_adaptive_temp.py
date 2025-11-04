import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from dataclasses import dataclass

# Add parent directory to path for importing Benchmark3D
sys.path.append(str(Path(__file__).parent.parent))
from run_3d_benchmark import Benchmark3D

# @dataclass
# class TemperatureTestResult:
#     """温度测试结果数据类"""
#     base_temps: np.ndarray
#     final_temps: np.ndarray
#     metrics: List[Dict[str, float]]
#     n_queries: List[int]

class TemperatureVisualizer:
    """温度机制可视化工具"""
    
    def __init__(self, output_dir: str = "."):
        """初始化可视化工具
        
        Args:
            output_dir: 输出图像文件的目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bench = Benchmark3D("dummy_path", test_mode=True)
    
    def plot_temperature_curves(self, save: bool = True) -> Tuple[Figure, Axes]:
        """绘制基础温度曲线与实际温度对比
        
        Args:
            save: 是否保存图像到文件
            
        Returns:
            fig: matplotlib图像对象
            ax: 坐标轴对象
        """
        n_queries_list = list(range(1, 31))
        base_temps = [self.bench.compute_base_temp_by_nqueries(n) for n in n_queries_list]
        
        key_points = {
            5: {'valid': 0.8, 'novelty': 0.3, 'recovery': 0.7},
            10: {'valid': 0.6, 'novelty': 0.5, 'recovery': 0.6},
            20: {'valid': 0.9, 'novelty': 0.2, 'recovery': 0.8}
        }
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(n_queries_list, base_temps, '-', color='lightblue', 
                label='Base Temperature', linewidth=2)
        
        # for queries, metrics in key_points.items():
        #     base_temp = self.bench.compute_base_temp_by_nqueries(queries)
        #     delta = self.bench.compute_delta_from_metrics(**metrics)
        #     final_temp = min(max(base_temp + delta, self.bench.T_min), self.bench.T_max)
            
        #     ax.scatter(queries, final_temp, color='darkblue', zorder=5)
        #     ax.annotate(
        #         f'T={final_temp:.2f}\nv={metrics["valid"]:.1f},n={metrics["novelty"]:.1f},r={metrics["recovery"]:.1f}',
        #         (queries, final_temp),
        #         xytext=(10, 10), textcoords='offset points',
        #         bbox=dict(facecolor='white', alpha=0.8)
        #     )
        
        ax.set_xlabel('Number of Queries')
        ax.set_ylabel('Temperature')
        ax.set_title('Temperature Adaptation')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if save:
            plt.savefig(self.output_dir / 'temperature_curves.png', dpi=300, bbox_inches='tight')
        
        return fig, ax

    def test_base_temp_curve(save_path: Optional[Path] = None) -> np.ndarray:
        """测试不同查询数量下的基础温度变化

        Args:
            save_path: 可选的图像保存路径

        Returns:
            np.ndarray: 不同查询数量对应的基础温度数组
        """
        bench = Benchmark3D("dummy_path", test_mode=True)
        
        # 测试不同查询数量
        n_queries_list = list(range(1, 31))
        temps = np.array([bench.compute_base_temp_by_nqueries(n) for n in n_queries_list])
        
        # 创建基础可视化
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(n_queries_list, temps, '-o', color='lightblue', label='Base Temperature')
        
        # # 添加关键点标注
        # key_points = [1, 5, 10, 20, 30]
        # for n in key_points:
        #     if n <= len(temps):
        #         idx = n - 1
        #         ax.annotate(
        #             f'T={temps[idx]:.2f}\nn={n}',
        #             (n, temps[idx]),
        #             xytext=(5, 5),
        #             textcoords='offset points',
        #             bbox=dict(facecolor='white', alpha=0.8)
        #         )
        
        ax.set_xlabel('Number of Queries')
        ax.set_ylabel('Base Temperature')
        ax.set_title('Base Temperature vs. Number of Queries')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return temps

    def plot_weight_heatmap(self, save: bool = True) -> Tuple[Figure, Axes]:
            """绘制权重影响热力图
            
            Args:
                save: 是否保存图像到文件
                
            Returns:
                fig: matplotlib图像对象
                ax: 坐标轴对象
            """
            valid_rates = np.linspace(0, 1, 20)
            novelty_rates = np.linspace(0, 1, 20)
            X, Y = np.meshgrid(valid_rates, novelty_rates)
            Z = np.zeros_like(X)
            
            for i in range(len(valid_rates)):
                for j in range(len(novelty_rates)):
                    Z[i,j] = self.bench.compute_delta_from_metrics(
                        valid=X[i,j], 
                        novelty=Y[i,j], 
                        recovery=0.5  # 固定recovery_rate为中等值
                    )
            
            fig, ax = plt.subplots(figsize=(10, 8))
            im = ax.imshow(Z, extent=[0,1,0,1], origin='lower', cmap='RdYlBu')
            plt.colorbar(im, ax=ax, label='Temperature Adjustment')
            
            ax.text(0.05, 0.95, 
                    'Weights:\nValid: 0.45\nNovelty: 0.35\nRecovery: 0.20', 
                    transform=ax.transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))
            
            ax.set_xlabel('Valid Rate')
            ax.set_ylabel('Novelty Rate')
            ax.set_title('Temperature Adjustment by Metrics\n(Recovery Rate = 0.5)')
            
            if save:
                plt.savefig(self.output_dir / 'weight_heatmap.png', dpi=300, bbox_inches='tight')
            
            return fig, ax
        
    def plot_temperature_evolution(self, save: bool = True) -> Tuple[Figure, Axes]:
            """绘制温度随样本动态变化过程
            
            Args:
                save: 是否保存图像到文件
                
            Returns:
                fig: matplotlib图像对象
                ax: 坐标轴对象
            """
            sample_metrics = [
                {'valid': 0.7, 'novelty': 0.3, 'recovery': 0.6, 'n_queries': 5},
                {'valid': 0.8, 'novelty': 0.4, 'recovery': 0.7, 'n_queries': 8},
                {'valid': 0.6, 'novelty': 0.5, 'recovery': 0.5, 'n_queries': 12},
                {'valid': 0.9, 'novelty': 0.2, 'recovery': 0.8, 'n_queries': 15},
                {'valid': 0.75, 'novelty': 0.35, 'recovery': 0.65, 'n_queries': 10}
            ]
            
            fig, ax = plt.subplots(figsize=(12, 6))
            x = range(len(sample_metrics))
            
            # 绘制基础温度
            base_temps = [self.bench.compute_base_temp_by_nqueries(m['n_queries']) 
                        for m in sample_metrics]
            ax.plot(x, base_temps, '--', color='lightgray', label='Base Temperature')
            
            # 绘制实际温度和各指标贡献
            final_temps = []
            for i, metrics in enumerate(sample_metrics):
                base_t = base_temps[i]
                delta = self.bench.compute_delta_from_metrics(**{k: metrics[k] for k in ['valid', 'novelty', 'recovery']})
                final_t = min(max(base_t + delta, self.bench.T_min), self.bench.T_max)
                final_temps.append(final_t)
                
                ax.annotate(
                    f'n_q={metrics["n_queries"]}\nΔT={delta:.2f}\nv={metrics["valid"]:.1f},n={metrics["novelty"]:.1f},r={metrics["recovery"]:.1f}',
                    (i, final_t),
                    xytext=(0, 10), 
                    textcoords='offset points',
                    ha='center',
                    bbox=dict(facecolor='white', alpha=0.8)
                )
            
            ax.plot(x, final_temps, '-o', color='darkblue', label='Final Temperature')
            ax.set_xlabel('Sample Index')
            ax.set_ylabel('Temperature')
            ax.set_title('Temperature Evolution')
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            if save:
                plt.savefig(self.output_dir / 'temperature_evolution.png', dpi=300, bbox_inches='tight')
            
            return fig, ax

    def test_metrics_impact():
        """测试不同指标组合对温度调整的影响"""
        bench = Benchmark3D("dummy_path", test_mode=True)
        
        # 测试场景：正常、全高、全低、混合
        scenarios = [
            ("Normal", {'valid': 0.8, 'novelty': 0.2, 'recovery': 0.8}),
            ("All High", {'valid': 0.95, 'novelty': 0.4, 'recovery': 0.95}),
            ("All Low", {'valid': 0.3, 'novelty': 0.1, 'recovery': 0.3}),
            ("Mixed", {'valid': 0.9, 'novelty': 0.1, 'recovery': 0.4})
        ]
        
        results = []
        n_queries = 10  # 固定查询数用于比较
        base_temp = bench.compute_base_temp_by_nqueries(n_queries)
        
        for name, metrics in scenarios:
            # 更新历史
            bench.update_sample_summary({
                'valid_rate': metrics['valid'],
                'novelty_rate': metrics['novelty'],
                'recovery_rate': metrics['recovery'],
                'n_queries': n_queries,
                'temp_used': base_temp
            })
            
            # 计算最终温度
            final_temp = bench.get_final_temperature(n_queries)
            results.append((name, metrics, base_temp, final_temp))
        
        # 打印结果
        print("\nMetrics Impact Test Results:")
        print("-" * 80)
        print(f"{'Scenario':<15} {'Valid':<8} {'Novelty':<8} {'Recovery':<8} {'Base T':<8} {'Final T':<8} {'Delta':<8}")
        print("-" * 80)
        for name, metrics, base_t, final_t in results:
            print(f"{name:<15} {metrics['valid']:<8.2f} {metrics['novelty']:<8.2f} "
                f"{metrics['recovery']:<8.2f} {base_t:<8.2f} {final_t:<8.2f} "
                f"{final_t-base_t:>+8.2f}")
        
        return results

    def test_continuous_adaptation():
        """测试连续样本下的温度变化"""
        bench = Benchmark3D("dummy_path", test_mode=True)
        
        # 模拟20个连续样本
        n_samples = 20
        n_queries_pattern = [5] * (n_samples//2) + [15] * (n_samples//2)  # 前后查询数不同
        
        # 生成模拟指标序列（引入一些随机波动）
        np.random.seed(42)
        def generate_metrics(base_value, noise=0.1):
            return np.clip(base_value + np.random.normal(0, noise, n_samples), 0, 1)
        
        valid_rates = generate_metrics(0.7)
        novelty_rates = generate_metrics(0.2)
        recovery_rates = generate_metrics(0.6)
        
        temperatures = []
        exploit_ratios = []
        
        for i in range(n_samples):
            # 更新历史
            bench.update_sample_summary({
                'valid_rate': valid_rates[i],
                'novelty_rate': novelty_rates[i],
                'recovery_rate': recovery_rates[i],
                'n_queries': n_queries_pattern[i],
                'temp_used': bench.last_temp or bench.temp0
            })
            
            # 计算温度
            temp = bench.get_final_temperature(n_queries_pattern[i])
            temperatures.append(temp)
            exploit_ratio = max(0.15, min(0.85, 1.0 - temp))
            exploit_ratios.append(exploit_ratio)
        
        # 绘制结果
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
        
        # 温度变化
        ax1.plot(temperatures, '-o', label='Temperature')
        ax1.set_ylabel('Temperature')
        ax1.set_title('Temperature Evolution')
        ax1.grid(True)
        ax1.legend()
        
        # 指标变化
        ax2.plot(valid_rates, label='Valid Rate', alpha=0.7)
        ax2.plot(novelty_rates, label='Novelty Rate', alpha=0.7)
        ax2.plot(recovery_rates, label='Recovery Rate', alpha=0.7)
        ax2.set_ylabel('Metrics')
        ax2.set_title('Metrics Evolution')
        ax2.grid(True)
        ax2.legend()
        
        # Exploit/Explore比例
        ax3.plot(exploit_ratios, '-o', label='Exploit Ratio', color='green')
        ax3.set_ylabel('Exploit Ratio')
        ax3.set_xlabel('Sample Index')
        ax3.set_title('Exploit/Explore Balance')
        ax3.grid(True)
        ax3.legend()
        
        plt.tight_layout()
        plt.savefig('continuous_adaptation.png')
        plt.close()
        
        return temperatures, exploit_ratios

# def main():
#     """运行所有测试并打印分析"""
#     print("Running Adaptive Temperature Tests\n")
    
#     print("1. Testing base temperature curve...")
#     base_temps = test_base_temp_curve()
#     print(f"  Base temperature range: [{min(base_temps):.3f}, {max(base_temps):.3f}]")
    
#     print("\n2. Testing metrics impact...")
#     metrics_results = test_metrics_impact()
    
#     print("\n3. Testing continuous adaptation...")
#     temps, exploit_ratios = test_continuous_adaptation()
#     print(f"  Temperature range: [{min(temps):.3f}, {max(temps):.3f}]")
#     print(f"  Exploit ratio range: [{min(exploit_ratios):.3f}, {max(exploit_ratios):.3f}]")
#     print(f"  Average temperature: {np.mean(temps):.3f}")
#     print(f"  Average exploit ratio: {np.mean(exploit_ratios):.3f}")
    
#     print("\nTest completed. Check base_temp_curve.png and continuous_adaptation.png for visualizations.")

def visualize_temperature_adaptation(output_dir: str = ".") -> None:
    """生成温度适应性机制的完整可视化分析
    
    包括：
    1. 基础温度与实际温度对比
    2. 权重影响热力图
    3. 温度随样本动态变化过程
    
    Args:
        output_dir: 图像输出目录
    """
    viz = TemperatureVisualizer(output_dir)
    
    # 生成所有可视化
    viz.plot_temperature_curves()
    viz.plot_weight_heatmap()
    viz.plot_temperature_evolution()
    
    plt.close('all')

if __name__ == "__main__":
    # 设置输出目录
    output_dir = Path(__file__).parent / "temp_viz"
    visualize_temperature_adaptation(output_dir)
    print(f"已生成温度机制可视化图表，保存在: {output_dir}")