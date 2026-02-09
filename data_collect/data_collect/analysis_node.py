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

# 设置英文字体，解决负号显示问题，适配论文图表
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

class ExperimentAnalysisNode(Node):
    def __init__(self):
        super().__init__('experiment_analysis_node')
        # 1. 路径配置（保持你的原有路径，可通过参数重写）
        self.declare_parameter('read_dir', '/home/suda/drone_ugv_ws/src/data_collect/experiment_results')
        self.declare_parameter('save_dir', '/home/suda/drone_ugv_ws/src/data_collect/analysis_results')
        self.read_dir = self.get_parameter('read_dir').get_parameter_value().string_value
        self.save_dir = self.get_parameter('save_dir').get_parameter_value().string_value
        
        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 2. 算法配置：名称+CSV前缀映射（核心，匹配你的文件名）
        self.algo_config = {
            'rl': {'name': 'PPO Scheduler', 'prefix': 'rl_experiment_data', 'data': []},
            'tan_xin': {'name': 'Greedy Strategy', 'prefix': 'tan_xin_experiment_data', 'data': []},
            'round_robin': {'name': 'Round-Robin Strategy', 'prefix': 'round_robin_experiment_data', 'data': []}
        }
        # 配色方案（和你原有一致，保持视觉统一）
        self.algo_colors = {'rl': '#2E86AB', 'tan_xin': '#A23B72', 'round_robin': '#F18F01'}
        
        # 3. 读取所有实验数据（仅保留前5次有效数据）
        self.read_all_experiment_data()
        
        # 4. 计算核心指标（均值+标准差）
        self.calculate_core_metrics()
        
        # 5. 生成可视化图表（合并双Y轴图+其他5图，共6图）
        self.generate_visualization()
        
        # 6. 统计显著性检验（Wilcoxon单侧检验）
        self.statistical_test()
        
        # 7. 输出Markdown实验结果表格（直接复制到论文）
        self.output_result_table()
        
        self.get_logger().info(f'\n✅ 对比实验分析完成！结果保存至：{self.save_dir}')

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

    def read_all_experiment_data(self):
        """读取所有算法的CSV数据，按前缀匹配，仅保留前5次"""
        if not os.path.exists(self.read_dir):
            self.get_logger().error(f'数据目录不存在：{self.read_dir}')
            return
        
        # 遍历目录下所有CSV文件
        for filename in os.listdir(self.read_dir):
            if not filename.endswith('.csv'):
                continue
            file_path = os.path.join(self.read_dir, filename)
            
            # 匹配对应算法，读取前5次
            for algo_key, config in self.algo_config.items():
                if config['prefix'] in filename and len(config['data']) < 5:
                    single_data = self.read_single_experiment_final(file_path)
                    if single_data is not None:
                        config['data'].append(single_data)
                        self.get_logger().debug(f'读取{config["name"]}数据：{filename}')
                    break
        
        # 打印数据读取统计
        self.get_logger().info('\n=== 数据读取统计 ===')
        for algo_key, config in self.algo_config.items():
            self.get_logger().info(f'{config["name"]}：{len(config["data"])}/5 次有效实验')

    def read_single_experiment_final(self, csv_path):
        """读取单次实验的**最终数据**（最后一行），提取核心指标"""
        try:
            df = pd.read_csv(csv_path, dtype=str).fillna(0)
            if len(df) == 0:
                return None
            final_row = df.iloc[-1]  # 实验结束的最后一行数据
            
            # 提取机器人任务数，计算队列方差
            robot_tasks = [
                self.safe_int(final_row.get('robot_0_task_count', 0)),
                self.safe_int(final_row.get('robot_1_task_count', 0)),
                self.safe_int(final_row.get('robot_2_task_count', 0))
            ]
            queue_variance = np.var(robot_tasks) if robot_tasks else 0.0
            
            # 总移动距离→单机器人平均移动距离
            total_move = self.safe_float(final_row.get('total_movement_distance', 0))
            avg_move = total_move / 3 if total_move > 0 else 0.0
            
            return {
                'total_time': self.safe_float(final_row.get('total_experiment_time', 0)),  # 总完成时间
                'queue_variance': queue_variance,  # 队列长度方差（负载均衡）
                'avg_wait_time': self.safe_float(final_row.get('avg_wait_time', 0)),      # 平均等待时间
                'avg_movement': avg_move,          # 单机器人平均移动距离
                'completion_rate': self.safe_float(final_row.get('completion_rate', 0)),  # 任务完成率
                'robot_tasks': robot_tasks         # 机器人任务数（用于后续分配图）
            }
        except Exception as e:
            self.get_logger().error(f'解析文件失败{csv_path}：{str(e)[:50]}')
            return None

    def read_single_experiment_timeseries(self, csv_path):
        """读取单次实验的**完整时序数据**，用于绘制趋势图"""
        try:
            df = pd.read_csv(csv_path, dtype=str).fillna(0)
            # 转换核心时序数值字段
            ts_cols = ['total_experiment_time', 'completion_rate', 'avg_wait_time',
                       'robot_0_idle_ratio', 'robot_1_idle_ratio', 'robot_2_idle_ratio']
            for col in ts_cols:
                df[col] = df[col].apply(self.safe_float)
            # 过滤有效时间（剔除负数，按时间升序）
            df = df[df['total_experiment_time'] >= 0].sort_values('total_experiment_time').reset_index(drop=True)
            return df
        except Exception as e:
            self.get_logger().warning(f'读取时序数据失败{csv_path}：{str(e)[:50]}')
            return pd.DataFrame()

    def calculate_core_metrics(self):
        """计算每个算法的核心指标：均值±标准差，兼容空数据"""
        self.metrics_summary = {}
        for algo_key, config in self.algo_config.items():
            valid_data = [d for d in config['data'] if d is not None]
            if not valid_data:
                self.metrics_summary[algo_key] = {k: {'mean': 0.0, 'std': 0.0} for k in ['total_time', 'queue_variance', 'avg_wait_time', 'avg_movement']}
                continue
            # 计算均值和标准差
            self.metrics_summary[algo_key] = {
                'total_time': {'mean': np.mean([d['total_time'] for d in valid_data]), 'std': np.std([d['total_time'] for d in valid_data])},
                'queue_variance': {'mean': np.mean([d['queue_variance'] for d in valid_data]), 'std': np.std([d['queue_variance'] for d in valid_data])},
                'avg_wait_time': {'mean': np.mean([d['avg_wait_time'] for d in valid_data]), 'std': np.std([d['avg_wait_time'] for d in valid_data])},
                'avg_movement': {'mean': np.mean([d['avg_movement'] for d in valid_data]), 'std': np.std([d['avg_movement'] for d in valid_data])},
                'robot_tasks_mean': [np.mean([d['robot_tasks'][i] for d in valid_data]) for i in range(3)]  # 机器人平均任务数
            }
        
        # 打印指标汇总（控制台查看）
        self.get_logger().info('\n=== 核心指标汇总（均值±标准差） ===')
        for algo_key, metrics in self.metrics_summary.items():
            self.get_logger().info(f'\n{self.algo_config[algo_key]["name"]}：')
            self.get_logger().info(f'总完成时间：{metrics["total_time"]["mean"]:.2f}±{metrics["total_time"]["std"]:.2f} s')
            self.get_logger().info(f'队列方差：{metrics["queue_variance"]["mean"]:.2f}±{metrics["queue_variance"]["std"]:.2f}')
            self.get_logger().info(f'平均等待时间：{metrics["avg_wait_time"]["mean"]:.2f}±{metrics["avg_wait_time"]["std"]:.2f} s')
            self.get_logger().info(f'平均移动距离：{metrics["avg_movement"]["mean"]:.2f}±{metrics["avg_movement"]["std"]:.2f} m')

    def generate_visualization(self):
        """生成可视化图表：双Y轴合并图 + 其他5图，共6个论文级图表"""
        algos = ['rl', 'tan_xin', 'round_robin']
        algo_names = [self.algo_config[a]['name'] for a in algos]
        colors = [self.algo_colors[a] for a in algos]
        
        # ========== 核心修改：双Y轴合并图（总完成时间+负载均衡）解决量纲/偏胖问题 ==========
        fig, ax1 = plt.subplots(figsize=(7, 5))  # 缩小宽度解决偏胖，7比8更紧凑
        x = np.arange(len(algo_names))
        width = 0.35  # 调窄柱子宽度，彻底解决"偏胖"
        
        # 左Y轴：总完成时间（主轴，对应算法配色，带误差线）
        y1 = [self.metrics_summary[a]['total_time']['mean'] for a in algos]
        y1err = [self.metrics_summary[a]['total_time']['std'] for a in algos]
        bars1 = ax1.bar(x - width/2, y1, width, yerr=y1err, capsize=4,
                        color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=0.5)  # 总完成时间统一蓝色

        ax1.set_xlabel('Scheduling Algorithm', fontsize=12, fontweight='medium')
        ax1.set_ylabel('Total Completion Time (s)', fontsize=12, fontweight='medium', color='#2E86AB')
        ax1.tick_params(axis='y', labelcolor='#2E86AB')
        ax1.set_xticks(x)
        ax1.set_xticklabels(algo_names, rotation=0)  # 名称简短无需旋转，更紧凑
        # 标注总完成时间数值
        for bar, val in zip(bars1, y1):
            ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20, f'{val:.1f}',
                     ha='center', va='bottom', fontsize=9, color='#2E86AB')
        
        # 右Y轴：队列长度方差（副轴，橙色统一配色，带误差线）
        ax2 = ax1.twinx()
        y2 = [self.metrics_summary[a]['queue_variance']['mean'] for a in algos]
        y2err = [self.metrics_summary[a]['queue_variance']['std'] for a in algos]
        bars2 = ax2.bar(x + width/2, y2, width, yerr=y2err, capsize=4,
                        color='#F18F01', alpha=0.8, edgecolor='black', linewidth=0.5)  # 队列方差统一橙色

        ax2.set_ylabel('Queue Length Variance', fontsize=12, fontweight='medium', color='#F18F01')
        ax2.tick_params(axis='y', labelcolor='#F18F01')
        # 标注队列方差数值
        for bar, val in zip(bars2, y2):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1, f'{val:.2f}',
                     ha='center', va='bottom', fontsize=9, color='#F18F01')
        
        # 合并图例（双Y轴图例整合，不杂乱）
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1+lines2, ['Total Completion Time (s)', 'Queue Length Variance'],
                   loc='upper left', framealpha=0.8, fontsize=10)
        ax1.grid(axis='y', alpha=0.3, linestyle=':')
        # 核心修改：降低suptitle的y值（从1.02→1.00），tight_layout加h_pad参数适配边距
        fig.suptitle('Total Completion Time & Load Balancing Comparison', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout(h_pad=1)  # h_pad增加垂直边距，避免标题/元素被裁切
        plt.savefig(os.path.join(self.save_dir, 'time_balance_combined.png'), bbox_inches='tight')  # 加bbox_inches='tight'强制适配所有元素
        plt.close()


        # ========== 原有3：多指标归一化雷达图 ==========
        try:
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, polar=True)
            metrics = ['total_time', 'queue_variance', 'avg_wait_time', 'avg_movement']
            angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
            angles += angles[:1]  # 闭合雷达图
            # 计算指标最大值（归一化用，跳过0值）
            max_vals = {m: max([self.metrics_summary[a][m]['mean'] for a in algos if self.metrics_summary[a][m]['mean']>0]) or 1.0 for m in metrics}
            # 绘制每个算法的雷达图
            for a in algos:
                values = [self.metrics_summary[a][m]['mean']/max_vals[m] for m in metrics]
                values += values[:1]
                ax.plot(angles, values, label=self.algo_config[a]['name'], color=self.algo_colors[a], linewidth=2)
                ax.fill(angles, values, color=self.algo_colors[a], alpha=0.1)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(['Total Time', 'Queue Variance', 'Avg Wait Time', 'Avg Movement'], fontsize=10)
            ax.set_ylim(0, 1)
            ax.set_title('Multi-Metric Performance Comparison (Normalized)', fontsize=14, pad=20)
            ax.legend(loc='upper right', framealpha=0.8)
            plt.tight_layout()
            plt.savefig(os.path.join(self.save_dir, 'multi_metric_radar.png'))
            plt.close()
        except Exception as e:
            self.get_logger().warning(f'生成雷达图失败：{str(e)}')

        # ========== 新增1：任务完成率时序趋势图（核心动态图，已修复pandas兼容） ==========
        fig, ax = plt.subplots(figsize=(10, 5))
        for a in algos:
            # 取该算法第一个有效CSV文件绘制趋势
            csv_files = [f for f in os.listdir(self.read_dir) if f.startswith(self.algo_config[a]['prefix']) and f.endswith('.csv')]
            if not csv_files:
                continue
            ts_df = self.read_single_experiment_timeseries(os.path.join(self.read_dir, csv_files[0]))
            if ts_df.empty:
                continue
            # 绘制趋势线+填充面积（.values转numpy，解决兼容问题）
            ax.plot(ts_df['total_experiment_time'].values, ts_df['completion_rate'].values,
                    color=self.algo_colors[a], linewidth=2, label=self.algo_config[a]['name'])
            ax.fill_between(ts_df['total_experiment_time'].values, 0, ts_df['completion_rate'].values,
                            color=self.algo_colors[a], alpha=0.1)

        ax.set_xlabel('Experiment Time (s)', fontsize=12)
        ax.set_ylabel('Task Completion Rate (%)', fontsize=12)
        ax.set_title('Task Completion Rate Trend Over Time', fontsize=14, pad=15)
        ax.set_ylim(0, 105)  # 完成率0-100%
        ax.legend(loc='lower right', framealpha=0.8)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'completion_rate_trend.png'))
        plt.close()

        # ========== 新增2：机器人任务数分配对比图（分组柱状，体现负载均衡） ==========
        fig, ax = plt.subplots(figsize=(8, 6))
        x = np.arange(3)  # 3个机器人
        width = 0.25      # 柱子宽度
        # 提取各算法机器人平均任务数
        rl_tasks = self.metrics_summary['rl']['robot_tasks_mean']
        tx_tasks = self.metrics_summary['tan_xin']['robot_tasks_mean']
        rr_tasks = self.metrics_summary['round_robin']['robot_tasks_mean']
        # 绘制分组柱状图
        ax.bar(x - width, rl_tasks, width, label='PPO Scheduler', color='#2E86AB', alpha=0.8)
        ax.bar(x, tx_tasks, width, label='Greedy Strategy', color='#A23B72', alpha=0.8)
        ax.bar(x + width, rr_tasks, width, label='Round-Robin', color='#F18F01', alpha=0.8)
        # 标注数值
        for i, v in enumerate(rl_tasks): ax.text(i-width, v+0.05, f'{v:.1f}', ha='center', fontsize=10)
        for i, v in enumerate(tx_tasks): ax.text(i, v+0.05, f'{v:.1f}', ha='center', fontsize=10)
        for i, v in enumerate(rr_tasks): ax.text(i+width, v+0.05, f'{v:.1f}', ha='center', fontsize=10)
        ax.set_xlabel('Robot ID', fontsize=12)
        ax.set_ylabel('Average Task Count (5 Experiments)', fontsize=12)
        ax.set_title('Robot Task Allocation Comparison', fontsize=14, pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(['Robot 0', 'Robot 1', 'Robot 2'])
        ax.legend(framealpha=0.8)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'robot_task_allocation.png'))
        plt.close()

        # ========== 新增3：机器人平均空闲率时序趋势图（体现资源利用率，已修复兼容） ==========
        fig, ax = plt.subplots(figsize=(10, 5))
        for a in algos:
            csv_files = [f for f in os.listdir(self.read_dir) if f.startswith(self.algo_config[a]['prefix']) and f.endswith('.csv')]
            if not csv_files:
                continue
            ts_df = self.read_single_experiment_timeseries(os.path.join(self.read_dir, csv_files[0]))
            if ts_df.empty:
                continue
            # 计算3个机器人平均空闲率
            ts_df['avg_idle'] = (ts_df['robot_0_idle_ratio'] + ts_df['robot_1_idle_ratio'] + ts_df['robot_2_idle_ratio']) / 3
            ax.plot(ts_df['total_experiment_time'].values, ts_df['avg_idle'].values,
                    color=self.algo_colors[a], linewidth=2, label=self.algo_config[a]['name'])
            ax.fill_between(ts_df['total_experiment_time'].values, 0, ts_df['avg_idle'].values,
                            color=self.algo_colors[a], alpha=0.1)

        ax.set_xlabel('Experiment Time (s)', fontsize=12)
        ax.set_ylabel('Average Robot Idle Ratio (%)', fontsize=12)
        ax.set_title('Average Robot Idle Ratio Trend Over Time', fontsize=14, pad=15)
        ax.legend(loc='upper right', framealpha=0.8)
        ax.grid(axis='y', alpha=0.3, linestyle=':')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'avg_idle_ratio_trend.png'))
        plt.close()

    def statistical_test(self):
        """Wilcoxon单侧符号秩检验（PPO vs 贪心/轮询，检验PPO更优）"""
        self.get_logger().info('\n=== 统计显著性检验结果（α=0.05，单侧检验） ===')
        rl_valid = [d['total_time'] for d in self.algo_config['rl']['data'] if d and d['total_time']>0]
        if len(rl_valid) < 3:
            self.get_logger().error('PPO有效数据不足（需≥3次），跳过检验')
            return
        
        # PPO vs 贪心
        tx_valid = [d['total_time'] for d in self.algo_config['tan_xin']['data'] if d and d['total_time']>0]
        if len(tx_valid) >= 3:
            min_len = min(len(rl_valid), len(tx_valid))
            stat, p = wilcoxon(rl_valid[:min_len], tx_valid[:min_len], alternative='less')
            self.get_logger().info(f'PPO vs 贪心策略：W={stat:.2f}, p={p:.4f}')
            self.get_logger().info(f'→ {"差异显著（PPO更优）" if p<0.05 else "无显著差异"}')
        else:
            self.get_logger().info('PPO vs 贪心策略：贪心数据不足，跳过检验')
        
        # PPO vs 轮询
        rr_valid = [d['total_time'] for d in self.algo_config['round_robin']['data'] if d and d['total_time']>0]
        if len(rr_valid) >= 3:
            min_len = min(len(rl_valid), len(rr_valid))
            stat, p = wilcoxon(rl_valid[:min_len], rr_valid[:min_len], alternative='less')
            self.get_logger().info(f'PPO vs 轮询策略：W={stat:.2f}, p={p:.4f}')
            self.get_logger().info(f'→ {"差异显著（PPO更优）" if p<0.05 else "无显著差异"}')
        else:
            self.get_logger().info('PPO vs 轮询策略：轮询数据不足，跳过检验')

    def output_result_table(self):
        """生成Markdown格式实验结果表，可直接复制到论文/飞书文档"""
        table_path = os.path.join(self.save_dir, 'experiment_results_table.md')
        with open(table_path, 'w', encoding='utf-8') as f:
            f.write('| 算法类型 | 总任务完成时间（s） | 队列长度方差 | 平均等待时间（s） | 单机器人平均移动距离（m） |\n')
            f.write('|----------|---------------------|--------------|-------------------|---------------------------|\n')
            for algo_key in ['rl', 'tan_xin', 'round_robin']:
                config = self.algo_config[algo_key]
                metrics = self.metrics_summary[algo_key]
                # 格式化均值±标准差
                t_time = f"{metrics['total_time']['mean']:.2f}±{metrics['total_time']['std']:.2f}"
                q_var = f"{metrics['queue_variance']['mean']:.2f}±{metrics['queue_variance']['std']:.2f}"
                a_wait = f"{metrics['avg_wait_time']['mean']:.2f}±{metrics['avg_wait_time']['std']:.2f}"
                a_move = f"{metrics['avg_movement']['mean']:.2f}±{metrics['avg_movement']['std']:.2f}"
                # 写入行
                f.write(f'| {config["name"]} | {t_time} | {q_var} | {a_wait} | {a_move} |\n')
        self.get_logger().info(f'实验结果表格已保存：{table_path}')

def main(args=None):
    rclpy.init(args=args)
    analysis_node = ExperimentAnalysisNode()
    rclpy.spin(analysis_node)
    analysis_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
