#!/usr/bin/env python3
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon
import ros2cli
import rclpy
from rclpy.node import Node

# 论文级图表配置：英文字体、高清分辨率、统一风格
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.titlepad'] = 15
plt.rcParams['axes.labelpad'] = 8

class AblationExperimentAnalysisNode(Node):
    def __init__(self):
        super().__init__('ablation_experiment_analysis_node')
        # 1. 路径配置（和你的对比实验保持一致）
        self.declare_parameter('read_dir', '/home/suda/drone_ugv_ws/src/data_collect/experiment_results')
        self.declare_parameter('save_dir', '/home/suda/drone_ugv_ws/src/data_collect/ablation_analysis_results')
        self.read_dir = self.get_parameter('read_dir').get_parameter_value().string_value
        self.save_dir = self.get_parameter('save_dir').get_parameter_value().string_value
        
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 2. 消融实验配置：核心！策略名称+CSV前缀+说明（匹配你的文件名）
        self.ablation_config = {
            'full_ppo': {
                'name': 'Full PPO Scheduler (Baseline)',
                'prefix': 'rl_experiment_data',
                'data': [],
                'color': '#2E86AB'  # 基准蓝色
            },
            'rl_version_1': {
                'name': 'Remove Anchor Dispatching',
                'prefix': 'rl_version_1',
                'data': [],
                'color': '#E63946'  # 红色
            },
            'rl_version_2': {
                'name': 'Remove Queue Reordering',
                'prefix': 'rl_version_2',
                'data': [],
                'color': '#F18F01'  # 橙色
            },
            'rl_version_3': {
                'name': 'Remove Nonlinear Penalty',
                'prefix': 'rl_version_3',
                'data': [],
                'color': '#4CAF50'  # 绿色
            }
        }
        
        # 3. 读取所有消融实验数据（仅保留前5次有效）
        self.read_all_ablation_data()
        
        # 4. 计算核心指标+性能损失率（核心：对比基准的损失百分比）
        self.calculate_ablation_metrics()
        
        # 5. 生成可视化图表（原有3图+新增1图，共4图）
        self.generate_ablation_visualization()
        
        # 6. 统计检验（消融版本 vs 完整PPO）
        self.ablation_statistical_test()
        
        # 7. 输出Markdown消融实验表格（论文格式）
        self.output_ablation_table()
        
        self.get_logger().info(f'\n✅ 消融实验分析完成！结果保存至：{self.save_dir}')

    def safe_float(self, val):
        """安全转换浮点型，避免数据解析错误"""
        try:
            return float(val)
        except (ValueError, TypeError, AttributeError):
            return 0.0

    def safe_int(self, val):
        """安全转换整型，避免数据解析错误"""
        try:
            return int(float(val))
        except (ValueError, TypeError, AttributeError):
            return 0

    def read_all_ablation_data(self):
        """读取所有消融版本的CSV数据，按前缀匹配"""
        if not os.path.exists(self.read_dir):
            self.get_logger().error(f'数据目录不存在：{self.read_dir}')
            return
        
        for filename in os.listdir(self.read_dir):
            if not filename.endswith('.csv'):
                continue
            file_path = os.path.join(self.read_dir, filename)
            
            # 匹配每个消融版本，读取前5次
            for exp_key, config in self.ablation_config.items():
                if config['prefix'] in filename and len(config['data']) < 5:
                    single_data = self.read_single_ablation_final(file_path)
                    if single_data is not None:
                        config['data'].append(single_data)
                        self.get_logger().debug(f'读取{config["name"]}数据：{filename}')
                    break
        
        # 打印读取统计
        self.get_logger().info('\n=== 消融实验数据读取统计 ===')
        for exp_key, config in self.ablation_config.items():
            self.get_logger().info(f'{config["name"]}：{len(config["data"])}/5 次有效实验')

    def read_single_ablation_final(self, csv_path):
        """读取单次消融实验的**最终数据**（最后一行），提取核心指标"""
        try:
            df = pd.read_csv(csv_path, dtype=str).fillna(0)
            if len(df) == 0:
                return None
            final_row = df.iloc[-1]
            
            # 计算队列长度方差
            robot_tasks = [
                self.safe_int(final_row.get('robot_0_task_count', 0)),
                self.safe_int(final_row.get('robot_1_task_count', 0)),
                self.safe_int(final_row.get('robot_2_task_count', 0))
            ]
            queue_variance = np.var(robot_tasks) if robot_tasks else 0.0
            
            return {
                'total_time': self.safe_float(final_row.get('total_experiment_time', 0)),  # 总完成时间
                'queue_variance': queue_variance,  # 负载均衡
                'avg_wait_time': self.safe_float(final_row.get('avg_wait_time', 0)),      # 平均等待时间
                'completion_rate': self.safe_float(final_row.get('completion_rate', 0))   # 完成率
            }
        except Exception as e:
            self.get_logger().error(f'解析文件失败{csv_path}：{str(e)[:50]}')
            return None

    def read_single_ablation_timeseries(self, csv_path):
        """读取单次消融实验的**完整时序数据**，用于绘制趋势图"""
        try:
            df = pd.read_csv(csv_path, dtype=str).fillna(0)
            # 转换核心时序字段
            ts_cols = ['total_experiment_time', 'avg_wait_time', 'completion_rate']
            for col in ts_cols:
                df[col] = df[col].apply(self.safe_float)
            # 过滤有效时间，升序排列
            df = df[df['total_experiment_time'] >= 0].sort_values('total_experiment_time').reset_index(drop=True)
            return df
        except Exception as e:
            self.get_logger().warning(f'读取消融时序数据失败{csv_path}：{str(e)[:50]}')
            return pd.DataFrame()

    def calculate_ablation_metrics(self):
        """计算消融实验指标：均值±标准差 + 性能损失率（对比基准）"""
        self.ablation_metrics = {}
        full_ppo_data = [d for d in self.ablation_config['full_ppo']['data'] if d is not None]
        
        # 基准（完整PPO）指标计算
        if not full_ppo_data:
            self.get_logger().error('完整PPO基准数据为空，无法计算性能损失率！')
            for exp_key in self.ablation_config:
                self.ablation_metrics[exp_key] = {'total_time': {'mean':0, 'std':0}, 'queue_variance': {'mean':0, 'std':0}, 'avg_wait_time': {'mean':0, 'std':0}, 'performance_loss':0.0}
            return
        
        full_metrics = {
            'total_time': {'mean': np.mean([d['total_time'] for d in full_ppo_data]), 'std': np.std([d['total_time'] for d in full_ppo_data])},
            'queue_variance': {'mean': np.mean([d['queue_variance'] for d in full_ppo_data]), 'std': np.std([d['queue_variance'] for d in full_ppo_data])},
            'avg_wait_time': {'mean': np.mean([d['avg_wait_time'] for d in full_ppo_data]), 'std': np.std([d['avg_wait_time'] for d in full_ppo_data])}
        }
        self.ablation_metrics['full_ppo'] = full_metrics
        full_total_time = full_metrics['total_time']['mean']
        
        # 各消融版本指标+性能损失率计算
        for exp_key in ['rl_version_1', 'rl_version_2', 'rl_version_3']:
            valid_data = [d for d in self.ablation_config[exp_key]['data'] if d is not None]
            if not valid_data:
                self.ablation_metrics[exp_key] = {'total_time': {'mean':0, 'std':0}, 'queue_variance': {'mean':0, 'std':0}, 'avg_wait_time': {'mean':0, 'std':0}, 'performance_loss':0.0}
                continue
            # 均值+标准差
            exp_metrics = {
                'total_time': {'mean': np.mean([d['total_time'] for d in valid_data]), 'std': np.std([d['total_time'] for d in valid_data])},
                'queue_variance': {'mean': np.mean([d['queue_variance'] for d in valid_data]), 'std': np.std([d['queue_variance'] for d in valid_data])},
                'avg_wait_time': {'mean': np.mean([d['avg_wait_time'] for d in valid_data]), 'std': np.std([d['avg_wait_time'] for d in valid_data])}
            }
            # 性能损失率：(消融版本总时间 - 基准总时间)/基准总时间 * 100%
            exp_metrics['performance_loss'] = (exp_metrics['total_time']['mean'] - full_total_time) / full_total_time * 100 if full_total_time > 0 else 0.0
            self.ablation_metrics[exp_key] = exp_metrics
        
        # 打印消融指标汇总
        self.get_logger().info('\n=== 消融实验核心指标汇总 ===')
        for exp_key, metrics in self.ablation_metrics.items():
            config = self.ablation_config[exp_key]
            self.get_logger().info(f'\n{config["name"]}：')
            self.get_logger().info(f'总完成时间：{metrics["total_time"]["mean"]:.2f}±{metrics["total_time"]["std"]:.2f} s')
            self.get_logger().info(f'队列方差：{metrics["queue_variance"]["mean"]:.2f}±{metrics["queue_variance"]["std"]:.2f}')
            self.get_logger().info(f'平均等待时间：{metrics["avg_wait_time"]["mean"]:.2f}±{metrics["avg_wait_time"]["std"]:.2f} s')
            if exp_key != 'full_ppo':
                self.get_logger().info(f'性能损失率：{metrics["performance_loss"]:.2f}%')

    def generate_ablation_visualization(self):
        """生成消融实验可视化：原有3图 + 新增1个时序趋势图"""
        exp_keys = ['full_ppo', 'rl_version_1', 'rl_version_2', 'rl_version_3']
        exp_names = [self.ablation_config[k]['name'] for k in exp_keys]
        exp_colors = [self.ablation_config[k]['color'] for k in exp_keys]
        
        # ========== 原有1：总任务完成时间对比（带误差线） ==========
        fig, ax = plt.subplots(figsize=(10, 6))
        y = [self.ablation_metrics[k]['total_time']['mean'] for k in exp_keys]
        yerr = [self.ablation_metrics[k]['total_time']['std'] for k in exp_keys]
        bars = ax.bar(exp_names, y, yerr=yerr, capsize=8, color=exp_colors, alpha=0.8)
        # 标注数值
        for bar, val in zip(bars, y):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, f'{val:.1f}', ha='center', va='bottom', fontsize=10)
        ax.set_ylabel('Total Completion Time (s)', fontsize=12)
        ax.set_title('Ablation Experiment: Total Task Completion Time', fontsize=14)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'ablation_total_time.png'))
        plt.close()

        # ========== 原有2：队列长度方差对比（负载均衡） ==========
        fig, ax = plt.subplots(figsize=(10, 6))
        y = [self.ablation_metrics[k]['queue_variance']['mean'] for k in exp_keys]
        yerr = [self.ablation_metrics[k]['queue_variance']['std'] for k in exp_keys]
        bars = ax.bar(exp_names, y, yerr=yerr, capsize=8, color=exp_colors, alpha=0.8)
        for bar, val in zip(bars, y):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1, f'{val:.2f}', ha='center', va='bottom', fontsize=10)
        ax.set_ylabel('Variance of Queue Length', fontsize=12)
        ax.set_title('Ablation Experiment: Load Balancing Performance', fontsize=14)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'ablation_queue_variance.png'))
        plt.close()

        # ========== 原有3：性能损失率对比（仅消融版本） ==========
        fig, ax = plt.subplots(figsize=(8, 5))
        loss_keys = ['rl_version_1', 'rl_version_2', 'rl_version_3']
        loss_names = [self.ablation_config[k]['name'] for k in loss_keys]
        loss_vals = [self.ablation_metrics[k]['performance_loss'] for k in loss_keys]
        loss_colors = [self.ablation_config[k]['color'] for k in loss_keys]
        # 绘制损失率柱状图
        bars = ax.bar(loss_names, loss_vals, color=loss_colors, alpha=0.8)
        for bar, val in zip(bars, loss_vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.set_ylabel('Performance Loss Rate (%)', fontsize=12)
        ax.set_title('Ablation Experiment: Performance Loss Rate (vs Full PPO)', fontsize=14)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'ablation_performance_loss.png'))
        plt.close()

        # ========== 新增：消融版本平均等待时间时序对比图（核心动态图） ==========
        fig, ax = plt.subplots(figsize=(12, 6))
        for exp_key in exp_keys:
            config = self.ablation_config[exp_key]
            # 取第一个有效CSV绘制趋势
            csv_files = [f for f in os.listdir(self.read_dir) if f.startswith(config['prefix']) and f.endswith('.csv')]
            if not csv_files:
                continue
            ts_df = self.read_single_ablation_timeseries(os.path.join(self.read_dir, csv_files[0]))
            if ts_df.empty:
                continue
            # 绘制趋势线+填充面积
            ax.plot(ts_df['total_experiment_time'].values, ts_df['avg_wait_time'].values,
                    color=config['color'], linewidth=2, label=config['name'])
            ax.fill_between(ts_df['total_experiment_time'].values, 0, ts_df['avg_wait_time'].values,
                    color=config['color'], alpha=0.1)

        ax.set_xlabel('Experiment Time (s)', fontsize=12)
        ax.set_ylabel('Average Task Waiting Time (s)', fontsize=12)
        ax.set_title('Ablation Experiment: Average Waiting Time Trend Over Time', fontsize=14)
        ax.legend(loc='upper left', frameon=True, framealpha=0.8, fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'ablation_wait_time_trend.png'))
        plt.close()

    def ablation_statistical_test(self):
        """Wilcoxon单侧检验：各消融版本 vs 完整PPO（检验PPO基准更优）"""
        self.get_logger().info('\n=== 消融实验统计检验结果（α=0.05，单侧检验） ===')
        full_ppo_valid = [d['total_time'] for d in self.ablation_config['full_ppo']['data'] if d and d['total_time']>0]
        if len(full_ppo_valid) < 3:
            self.get_logger().error('完整PPO基准数据不足（≥3次），跳过检验')
            return
        
        # 逐个检验消融版本
        for exp_key in ['rl_version_1', 'rl_version_2', 'rl_version_3']:
            config = self.ablation_config[exp_key]
            exp_valid = [d['total_time'] for d in config['data'] if d and d['total_time']>0]
            if len(exp_valid) < 3:
                self.get_logger().info(f'{config["name"]}：有效数据不足，跳过检验')
                continue
            # 配对检验（取最小长度）
            min_len = min(len(full_ppo_valid), len(exp_valid))
            stat, p = wilcoxon(full_ppo_valid[:min_len], exp_valid[:min_len], alternative='less')
            self.get_logger().info(f'\n{config["name"]} vs Full PPO：W={stat:.2f}, p={p:.4f}')
            self.get_logger().info(f'→ {"差异显著（基准更优）" if p<0.05 else "无显著差异"}')

    def output_ablation_table(self):
        """生成Markdown消融实验表格，可直接复制到论文"""
        table_path = os.path.join(self.save_dir, 'ablation_experiment_table.md')
        with open(table_path, 'w', encoding='utf-8') as f:
            f.write('| Experimental Configuration | Total Completion Time (s) | Queue Length Variance | Average Waiting Time (s) | Performance Loss Rate (vs Full PPO) |\n')
            f.write('|----------------------------|---------------------------|-----------------------|-------------------------|------------------------------------------|\n')
            # 先写基准
            full_m = self.ablation_metrics['full_ppo']
            f.write(f'| {self.ablation_config["full_ppo"]["name"]} | {full_m["total_time"]["mean"]:.2f}±{full_m["total_time"]["std"]:.2f} | {full_m["queue_variance"]["mean"]:.2f}±{full_m["queue_variance"]["std"]:.2f} | {full_m["avg_wait_time"]["mean"]:.2f}±{full_m["avg_wait_time"]["std"]:.2f} | - |\n')
            # 再写消融版本
            for exp_key in ['rl_version_1', 'rl_version_2', 'rl_version_3']:
                config = self.ablation_config[exp_key]
                m = self.ablation_metrics[exp_key]
                t_time = f"{m['total_time']['mean']:.2f}±{m['total_time']['std']:.2f}"
                q_var = f"{m['queue_variance']['mean']:.2f}±{m['queue_variance']['std']:.2f}"
                a_wait = f"{m['avg_wait_time']['mean']:.2f}±{m['avg_wait_time']['std']:.2f}"
                loss = f"{m['performance_loss']:.2f}%" if m['performance_loss']>0 else '-'
                f.write(f'| {config["name"]} | {t_time} | {q_var} | {a_wait} | {loss} |\n')
        self.get_logger().info(f'消融实验表格已保存：{table_path}')

def main(args=None):
    rclpy.init(args=args)
    ablation_node = AblationExperimentAnalysisNode()
    rclpy.spin(ablation_node)
    ablation_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
