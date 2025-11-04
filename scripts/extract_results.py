#!/usr/bin/env python3
import json
import os
import glob
import csv
import argparse
from typing import Dict, Any, List

def extract_metric(data: Dict[str, Any], keys: List[str], default=None) -> float:
    """从数据中提取指标，支持多种数据格式和位置"""
    # 1. 直接从statistics中获取
    if 'statistics' in data:
        for key in keys:
            if key in data['statistics']:
                stat = data['statistics'][key]
                if isinstance(stat, dict) and 'mean' in stat:
                    return float(stat['mean'])

    # 2. 从顶层获取
    for key in keys:
        if key in data:
            value = data[key]
            # 如果是字典且包含mean
            if isinstance(value, dict) and 'mean' in value:
                return float(value['mean'])
            # 如果是数值
            elif isinstance(value, (int, float)):
                return float(value)
            # 如果是字符串但可以转换为数值
            elif isinstance(value, str) and value.replace('.', '').isdigit():
                return float(value)
    
    return default if default is not None else float('nan')

def process_result_file(file_path: str) -> Dict[str, Any]:
    """处理单个结果文件，提取关键指标"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        filename = os.path.basename(file_path)
        
        # 提取指标
        metrics = {}
        
        # 从 statistics 中提取主要指标
        if 'statistics' in data:
            stats = data['statistics']
            for metric in ['valid_rate', 'novelty_rate', 'recovery_rate']:
                if metric in stats and isinstance(stats[metric], dict):
                    metrics[metric] = float(stats[metric].get('mean', 0))
        
        # 提取 token 使用量（可能在不同位置）
        total_tokens = None
        if 'token_usage' in data:
            if isinstance(data['token_usage'], dict):
                total_tokens = data['token_usage'].get('total_tokens')
        if total_tokens is None:
            total_tokens = extract_metric(data, ['total_tokens', 'tokens'])
        metrics['total_tokens'] = total_tokens if total_tokens is not None else float('nan')
        
        # 提取成本（可能在不同位置）
        total_cost = None
        if 'cost' in data:
            if isinstance(data['cost'], dict):
                total_cost = data['cost'].get('total_cost')
            else:
                total_cost = data['cost']
        if total_cost is None:
            total_cost = extract_metric(data, ['total_cost'])
        metrics['total_cost'] = float(total_cost) if total_cost is not None else float('nan')
        
        return {
            'filename': filename,
            **metrics
        }
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Extract metrics from benchmark results')
    parser.add_argument('--results-dir', type=str, default='./_HypoSpace-main/3d/results',
                      help='Directory containing result JSON files')
    parser.add_argument('--output', type=str, default='final_results_comparison.csv',
                      help='Output CSV file path')
    args = parser.parse_args()

    # 获取所有JSON文件
    results_pattern = os.path.join(args.results_dir, '*.json')
    result_files = glob.glob(results_pattern)

    if not result_files:
        print(f"No JSON files found in {args.results_dir}")
        return

    print(f"Found {len(result_files)} result files")

    # 处理所有文件
    results = []
    for file_path in result_files:
        try:
            result = process_result_file(file_path)
            if result:
                results.append(result)
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            continue

    if not results:
        print("No valid results extracted")
        return

    # 确定CSV列顺序
    columns = ['filename', 'valid_rate', 'novelty_rate', 'recovery_rate',
              'total_tokens', 'total_cost']

    # 写入CSV
    output_path = args.output
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        
        # 写入各个文件的结果，按文件名排序
        for result in sorted(results, key=lambda x: x['filename']):
            row_dict = {k: result.get(k, 'N/A') for k in columns}
            # 格式化浮点数
            for k, v in row_dict.items():
                if isinstance(v, float):
                    if k == 'total_tokens':
                        row_dict[k] = f"{v:,.0f}"
                    else:
                        row_dict[k] = f"{v:.3f}"
            writer.writerow(row_dict)
        
        # 计算并写入平均值
        avg_row = {'filename': 'AVERAGE'}
        for col in columns[1:]:  # 跳过filename列
            values = [float(r[col]) for r in results if isinstance(r.get(col), (int, float))]
            if values:
                avg = sum(values) / len(values)
                if col == 'total_tokens':
                    avg_row[col] = f"{avg:,.0f}"
                else:
                    avg_row[col] = f"{avg:.3f}"
            else:
                avg_row[col] = 'N/A'
        writer.writerow(avg_row)

    print(f"\nResults written to {output_path}")
    
    # 打印表格形式的报告
    print("\nResults Summary:")
    print("-" * 100)
    print(f"{'Filename':<40} {'Valid':<8} {'Novelty':<8} {'Recovery':<8} {'Tokens':<12} {'Cost':<8}")
    print("-" * 100)
    
    for result in sorted(results, key=lambda x: x['filename']):
        # 格式化输出每一行
        tokens = result.get('total_tokens', 0)
        if isinstance(tokens, (int, float)):
            tokens = f"{tokens:,.0f}"
        
        print(f"{result['filename']:<40} "
              f"{result.get('valid_rate', 'N/A'):>7.3f} "
              f"{result.get('novelty_rate', 'N/A'):>7.3f} "
              f"{result.get('recovery_rate', 'N/A'):>7.3f} "
              f"{tokens:>11} "
              f"{result.get('total_cost', 'N/A'):>7.3f}")
    
    print("-" * 100)
    # 打印平均值行
    print(f"{'AVERAGE':<40} "
          f"{float(avg_row['valid_rate']):>7.3f} "
          f"{float(avg_row['novelty_rate']):>7.3f} "
          f"{float(avg_row['recovery_rate']):>7.3f} "
          f"{avg_row['total_tokens']:>11} "
          f"{float(avg_row['total_cost']):>7.3f}")
    print("-" * 100)

if __name__ == '__main__':
    main()