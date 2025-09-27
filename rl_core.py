# rl_core_optimized.py
import numpy as np
import json
import os
from datetime import datetime
import heapq
from collections import deque
import time

try:
    import cupy as cp
    CUDA_AVAILABLE = True
    print("CUDA支持已启用，使用GPU加速")
except ImportError:
    cp = np
    CUDA_AVAILABLE = False
    print("CUDA不可用，使用CPU计算")

# SumTree数据结构用于优先经验回放
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(left + 1, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

class QLearningAgent:
    def __init__(self, learning_rate=0.5, discount_factor=0.95, exploration_rate=1.0, 
                 exploration_decay=0.9995, use_cuda=True, 
                 replay_alpha=0.6, replay_beta=0.4, replay_capacity=10000,
                 n_step=3, trace_decay=0.9, curiosity_beta=0.2, ucb_c=1.0):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_decay = exploration_decay
        self.epsilon_min = 0.01
        
        self.use_cuda = use_cuda and CUDA_AVAILABLE
        self.xp = cp if self.use_cuda else np
        
        self.success_count = 0
        self.total_episodes = 0
        self.success_rates = []
        
        # 当前训练周期的成功率统计
        self.current_success_count = 0
        self.current_episode_count = 0
        
        self.maze_depth = 20
        self.maze_height = 4
        self.maze_width = 4
        
        # 0: 空地, 1: 墙, 2: 陷阱, 3: 终点, 4: 起点
        self.maze_layout = self.xp.array([
            # 第一层
            [
                [4, 0, 0, 0],
                [0, 1, 0, 2],
                [0, 0, 1, 0],
                [2, 0, 0, 0]
            ],
            # 第二层
            [
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0]
            ],
            # 第三层
            [
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 2]
            ],
            # 第四层
            [
                [0, 0, 0, 0],
                [2, 1, 2, 0],
                [0, 0, 2, 0],
                [1, 0, 0, 2]
            ],
            # 第五层
            [
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [1, 0, 2, 0],
                [0, 2, 0, 0]
            ],
            # 重复结构以增加深度
            [
                [0, 0, 0, 0],
                [0, 1, 0, 2],
                [0, 0, 1, 0],
                [2, 0, 0, 0]
            ],
            [
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0]
            ],
            [
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 2]
            ],
            [
                [0, 0, 0, 0],
                [2, 1, 2, 0],
                [0, 0, 2, 0],
                [1, 0, 0, 2]
            ],
            [
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [1, 0, 2, 0],
                [0, 2, 0, 0]
            ],
            [
                [0, 0, 0, 0],
                [0, 1, 0, 2],
                [0, 0, 1, 0],
                [2, 0, 0, 0]
            ],
            [
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0]
            ],
            [
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 2]
            ],
            [
                [0, 0, 0, 0],
                [2, 1, 2, 0],
                [0, 0, 2, 0],
                [1, 0, 0, 2]
            ],
            [
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [1, 0, 2, 0],
                [0, 2, 0, 0]
            ],
            [
                [0, 0, 0, 0],
                [0, 1, 0, 2],
                [0, 0, 1, 0],
                [2, 0, 0, 0]
            ],
            [
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0]
            ],
            [
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 2]
            ],
            [
                [0, 0, 0, 0],
                [2, 1, 2, 0],
                [0, 0, 2, 0],
                [1, 0, 0, 2]
            ],
            [
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [1, 0, 2, 0],
                [0, 2, 0, 3]
            ],
        ])
        
        # 动作: 0:上, 1:右, 2:下, 3:左, 4:上升, 5:下降
        self.q_table = self.xp.random.uniform(-0.01, 0.01, 
                                        (self.maze_depth, self.maze_height, self.maze_width, 6))
        
        # Double Q-Learning 的第二张Q表
        self.q_table2 = self.xp.random.uniform(-0.01, 0.01, 
                                         (self.maze_depth, self.maze_height, self.maze_width, 6))
        
        self.visit_counts = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width))
        self.action_visits = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width, 6))
        
        # 训练统计
        self.episodes = 0
        self.max_episodes = 1000
        self.total_rewards = []
        
        # 添加奖励记忆
        self.reward_memory = {}
        
        # 经验回放缓冲区
        self.batch_size = 32
        self.experience_buffer = []
        
        # 优先经验回放参数
        self.replay_alpha = replay_alpha
        self.replay_beta = replay_beta
        self.replay_beta_increment = 0.001
        self.replay_capacity = replay_capacity
        self.priority_tree = SumTree(replay_capacity)
        self.max_priority = 1.0
        
        # N-step Q-learning
        self.n_step = n_step
        self.state_buffer = deque(maxlen=n_step)
        self.action_buffer = deque(maxlen=n_step)
        self.reward_buffer = deque(maxlen=n_step)
        
        # 资格迹
        self.trace_decay = trace_decay
        self.eligibility_traces = self.xp.zeros_like(self.q_table)
        
        # 好奇心驱动探索
        self.curiosity_beta = curiosity_beta
        self.state_visitation = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width))
        
        # UCB探索参数
        self.ucb_c = ucb_c
        
        # 课程学习阶段
        self.curriculum_stages = [
            {"max_steps": 200, "epsilon": 1.0, "maze_complexity": 0.5},
            {"max_steps": 150, "epsilon": 0.7, "maze_complexity": 0.7},
            {"max_steps": 100, "epsilon": 0.5, "maze_complexity": 0.9},
            {"max_steps": 50, "epsilon": 0.3, "maze_complexity": 1.0}
        ]
        self.current_stage = 0
        self.max_steps = self.curriculum_stages[self.current_stage]["max_steps"]
        
        # 分层强化学习
        self.subgoals = []
        self.options = {}
        self.define_subgoals()
        
        # 当前状态
        self.current_pos = None
        
    def set_custom_maze(self, maze_layout):
        """设置自定义3D迷宫布局"""
        self.maze_layout = self.xp.array(maze_layout)
        self.maze_depth, self.maze_height, self.maze_width = maze_layout.shape
        
        # 重新初始化Q表
        self.q_table = self.xp.random.uniform(-0.01, 0.01, 
                                        (self.maze_depth, self.maze_height, self.maze_width, 6))
        self.q_table2 = self.xp.random.uniform(-0.01, 0.01, 
                                         (self.maze_depth, self.maze_height, self.maze_width, 6))
        
        # 重置访问计数
        self.visit_counts = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width))
        self.action_visits = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width, 6))
        
        # 重置训练统计
        self.episodes = 0
        self.total_rewards = []
        
        # 重置经验回放
        self.experience_buffer = []
        self.priority_tree = SumTree(self.replay_capacity)
        self.max_priority = 1.0
        
        # 重置状态访问计数
        self.state_visitation = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width))
        
        # 重新定义子目标
        self.define_subgoals()
        
    def get_reward(self, cell_type, state, action):
        """奖励函数（优化版本）"""
        base_reward = 0
        if cell_type == 0:  # 空地
            base_reward = -0.01
        elif cell_type == 1:  # 墙
            base_reward = -1
        elif cell_type == 2:  # 陷阱
            base_reward = -10
        elif cell_type == 3:  # 终点
            base_reward = 20
        
        # 添加探索奖励
        z, y, x = state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):  # Check if it's a CuPy array
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        # 确保状态是标量值
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        visit_count = float(self.visit_counts[z, y, x]) if self.use_cuda else self.visit_counts[z, y, x]
        if visit_count < 5:
            base_reward += 0.1
        
        # 记录奖励 - 使用元组作为键
        state_tuple = (int(z), int(y), int(x))
        self.reward_memory[(state_tuple, action)] = base_reward
        
        return base_reward
        
    def choose_action(self, state):
        """选择动作（优化版本）"""
        z, y, x = state
        self.visit_counts[z, y, x] += 1
        
        # 自适应探索率
        visit_count = float(self.visit_counts[z, y, x]) if self.use_cuda else self.visit_counts[z, y, x]
        if visit_count < 10:
            dynamic_epsilon = max(self.epsilon_min, self.epsilon * 0.9)
        elif visit_count < 50:
            dynamic_epsilon = max(self.epsilon_min, self.epsilon * 0.7)
        else:
            dynamic_epsilon = max(self.epsilon_min, self.epsilon * 0.5)
        
        # 分层强化学习：有50%概率使用选项策略
        if np.random.random() < 0.5 and self.options:
            option_action = self.choose_option(state)
            if option_action is not None:
                return option_action
        
        # ε-贪婪策略
        if np.random.uniform(0, 1) < dynamic_epsilon:
            # 探索时，随机选择动作
            return np.random.randint(0, 6)  # 6个可能的动作
        else:
            # 利用时，选择Q值最高的动作
            q_values = (self.q_table[z, y, x, :] + self.q_table2[z, y, x, :]) / 2
            if self.use_cuda:
                q_values = cp.asnumpy(q_values)
            
            max_q = np.max(q_values)
            
            # 如果有多个动作具有相同的最大Q值，随机选择一个
            if np.sum(q_values == max_q) > 1:
                best_actions = np.where(q_values == max_q)[0]
                return np.random.choice(best_actions)
            
            return np.argmax(q_values)
    
    def choose_action_ucb(self, state):
        """使用UCB探索策略选择动作"""
        z, y, x = state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        z, y, x = int(z), int(y), int(x)
        
        total_visits = np.sum(self.visit_counts)
        
        # 计算每个动作的UCB值
        q_values = (self.q_table[z, y, x, :] + self.q_table2[z, y, x, :]) / 2
        action_visits = self.action_visits[z, y, x, :]
        
        # 避免除以零
        action_visits = np.maximum(action_visits, 1)
        
        # UCB公式: Q(s,a) + c * sqrt(ln(N) / n(s,a))
        exploration_bonus = self.ucb_c * np.sqrt(np.log(total_visits + 1) / action_visits)
        ucb_values = q_values + exploration_bonus
        
        if self.use_cuda:
            ucb_values = cp.asnumpy(ucb_values)
        
        return np.argmax(ucb_values)
    
    def update_q_value_double(self, state, action, reward, next_state, terminated):
        """Double Q-Learning更新"""
        z, y, x = state
        next_z, next_y, next_x = next_state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        if hasattr(next_z, 'get'):
            next_z = next_z.get()
        if hasattr(next_y, 'get'):
            next_y = next_y.get()
        if hasattr(next_x, 'get'):
            next_x = next_x.get()
        
        if hasattr(next_z, 'item'):
            next_z = next_z.item()
        if hasattr(next_y, 'item'):
            next_y = next_y.item()
        if hasattr(next_x, 'item'):
            next_x = next_x.item()
        
        z, y, x = int(z), int(y), int(x)
        next_z, next_y, next_x = int(next_z), int(next_y), int(next_x)
        
        # 随机选择使用哪个Q表选择动作，哪个评估
        if np.random.rand() < 0.5:
            # 使用Q表A选择动作，Q表B评估
            best_action = np.argmax(self.q_table[next_z, next_y, next_x, :])
            target = reward + self.gamma * self.q_table2[next_z, next_y, next_x, best_action]
            
            # 更新Q表A
            old_value = self.q_table[z, y, x, action]
            self.q_table[z, y, x, action] = old_value + self.lr * (target - old_value)
        else:
            # 使用Q表B选择动作，Q表A评估
            best_action = np.argmax(self.q_table2[next_z, next_y, next_x, :])
            target = reward + self.gamma * self.q_table[next_z, next_y, next_x, best_action]
            
            # 更新Q表B
            old_value = self.q_table2[z, y, x, action]
            self.q_table2[z, y, x, action] = old_value + self.lr * (target - old_value)
        
        # 更新动作访问计数
        self.action_visits[z, y, x, action] += 1
        
        # 只在终止状态下衰减探索率
        if terminated:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def add_experience(self, state, action, reward, next_state, terminated):
        """添加经验到优先回放缓冲区"""
        experience = (state, action, reward, next_state, terminated)
        self.priority_tree.add(self.max_priority, experience)
    
    def sample_batch(self, batch_size):
        """从优先回放缓冲区采样批次"""
        batch = []
        weights = np.empty(batch_size, dtype=np.float32)
        indices = np.empty(batch_size, dtype=np.int32)
        
        # 计算总优先级
        total_priority = self.priority_tree.total()
        
        # 采样
        for i in range(batch_size):
            # 根据优先级采样
            priority_segment = total_priority * (i + np.random.random()) / batch_size
            idx, priority, experience = self.priority_tree.get(priority_segment)
            
            batch.append(experience)
            indices[i] = idx
            
            # 计算重要性采样权重
            prob = priority / total_priority
            weights[i] = (batch_size * prob) ** -self.replay_beta
        
        # 归一化权重
        weights = weights / np.max(weights)
        
        # 增加β值
        self.replay_beta = min(1.0, self.replay_beta + self.replay_beta_increment)
        
        return batch, weights, indices
    
    def update_priorities(self, indices, errors):
        """更新经验的优先级"""
        for idx, error in zip(indices, errors):
            priority = (abs(error) + 1e-5) ** self.replay_alpha
            self.priority_tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
    
    def get_curiosity_reward(self, state, next_state):
        """计算好奇心奖励"""
        z, y, x = state
        nz, ny, nx = next_state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        if hasattr(nz, 'get'):
            nz = nz.get()
        if hasattr(ny, 'get'):
            ny = ny.get()
        if hasattr(nx, 'get'):
            nx = nx.get()
        
        if hasattr(nz, 'item'):
            nz = nz.item()
        if hasattr(ny, 'item'):
            ny = ny.item()
        if hasattr(nx, 'item'):
            nx = nx.item()
        
        z, y, x = int(z), int(y), int(x)
        nz, ny, nx = int(nz), int(ny), int(nx)
        
        # 基于状态访问频率的好奇心奖励
        state_count = self.state_visitation[z, y, x]
        next_state_count = self.state_visitation[nz, ny, nx]
        
        # 访问次数越少，好奇心奖励越高
        curiosity = 1.0 / (1.0 + min(state_count, next_state_count))
        return self.curiosity_beta * curiosity
    
    def update_curiosity(self, state, next_state):
        """更新状态访问计数"""
        z, y, x = state
        nz, ny, nx = next_state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        if hasattr(nz, 'get'):
            nz = nz.get()
        if hasattr(ny, 'get'):
            ny = ny.get()
        if hasattr(nx, 'get'):
            nx = nx.get()
        
        if hasattr(nz, 'item'):
            nz = nz.item()
        if hasattr(ny, 'item'):
            ny = ny.item()
        if hasattr(nx, 'item'):
            nx = nx.item()
        
        z, y, x = int(z), int(y), int(x)
        nz, ny, nx = int(nz), int(ny), int(nx)
        
        # 更新状态访问计数
        self.state_visitation[z, y, x] += 1
        self.state_visitation[nz, ny, nx] += 1
    
    def update_with_traces(self, state, action, reward, next_state, terminated):
        """使用资格迹更新Q值"""
        z, y, x = state
        next_z, next_y, next_x = next_state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        if hasattr(next_z, 'get'):
            next_z = next_z.get()
        if hasattr(next_y, 'get'):
            next_y = next_y.get()
        if hasattr(next_x, 'get'):
            next_x = next_x.get()
        
        if hasattr(next_z, 'item'):
            next_z = next_z.item()
        if hasattr(next_y, 'item'):
            next_y = next_y.item()
        if hasattr(next_x, 'item'):
            next_x = next_x.item()
        
        z, y, x = int(z), int(y), int(x)
        next_z, next_y, next_x = int(next_z), int(next_y), int(next_x)
        
        # Q-learning更新公式
        old_value = (self.q_table[z, y, x, action] + self.q_table2[z, y, x, action]) / 2
        
        if terminated:
            next_max = 0
        else:
            next_max = self.xp.max((self.q_table[next_z, next_y, next_x, :] + 
                                  self.q_table2[next_z, next_y, next_x, :]) / 2)
        
        td_error = reward + self.gamma * next_max - old_value
        
        # 更新资格迹
        self.eligibility_traces *= self.gamma * self.trace_decay
        self.eligibility_traces[z, y, x, action] += 1
        
        # 更新所有状态的Q值
        self.q_table += self.lr * td_error * self.eligibility_traces
        self.q_table2 += self.lr * td_error * self.eligibility_traces
        
        # 只在终止状态下衰减探索率
        if terminated:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            # 重置资格迹
            self.eligibility_traces = self.xp.zeros_like(self.q_table)
    
    def define_subgoals(self):
        """定义子目标（分层强化学习）"""
        self.subgoals = []
        
        # 识别楼层转换点作为子目标
        for z in range(self.maze_depth):
            for y in range(self.maze_height):
                for x in range(self.maze_width):
                    # 检查是否是楼梯或关键路径点
                    if self.is_subgoal_candidate(z, y, x):
                        self.subgoals.append((z, y, x))
        
        # 为每个子目标创建选项(option)，只处理可达的子目标
        self.options = {}
        valid_subgoals = []
        
        for subgoal in self.subgoals:
            option_policy = self.create_option_policy(subgoal)
            # 只有当选项策略不为空时才保留这个子目标
            if option_policy:
                self.options[subgoal] = option_policy
                valid_subgoals.append(subgoal)
        
        self.subgoals = valid_subgoals

    
    def is_subgoal_candidate(self, z, y, x):
        """检查是否是子目标候选"""
        # 检查是否是楼梯位置
        if z > 0 and self.maze_layout[z-1, y, x] != 1:  # 下方有通道
            return True
        if z < self.maze_depth - 1 and self.maze_layout[z+1, y, x] != 1:  # 上方有通道
            return True
        
        # 检查是否是关键路径点（连接多个方向）
        open_directions = 0
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = y + dy, x + dx
            if 0 <= ny < self.maze_height and 0 <= nx < self.maze_width and self.maze_layout[z, ny, nx] != 1:
                open_directions += 1
        
        return open_directions >= 3  # 连接至少三个方向
    
    def create_option_policy(self, subgoal):
        """创建到达子目标的策略"""
        # 使用简单的搜索算法创建策略
        option_policy = {}
        
        # 计算到子目标的最短路径
        paths = self.calculate_shortest_paths(subgoal)
        
        for state in paths:
            if paths[state]:  # 确保路径不为空
                option_policy[state] = paths[state][0]  # 路径上的第一个动作
        
        return option_policy
    
    def calculate_shortest_paths(self, target):
        """计算到目标的最短路径（使用Dijkstra算法）"""
        paths = {}
        distances = {}
        pq = []
        
        # 初始化距离
        for z in range(self.maze_depth):
            for y in range(self.maze_height):
                for x in range(self.maze_width):
                    state = (z, y, x)
                    distances[state] = float('inf')
                    paths[state] = []
        
        # 设置目标距离为0
        distances[target] = 0
        heapq.heappush(pq, (0, target))
        
        while pq:
            dist, state = heapq.heappop(pq)
            z, y, x = state
            
            # 如果找到更短的路径，跳过
            if dist > distances[state]:
                continue
            
            # 检查所有可能的移动
            for action in range(6):
                new_state, hit_wall = self.move_agent(state, action)
                if not hit_wall and self.maze_layout[new_state] != 1:  # 不是墙
                    new_dist = dist + 1
                    if new_dist < distances[new_state]:
                        distances[new_state] = new_dist
                        paths[new_state] = paths[state] + [action]
                        heapq.heappush(pq, (new_dist, new_state))
        
        return paths
    
    def choose_option(self, state):
        """选择最合适的选项"""
        z, y, x = state
        
        # 确保状态是标量值
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        z, y, x = int(z), int(y), int(x)
        state = (z, y, x)
        
        # 计算到每个子目标的距离
        distances = {}
        for subgoal in self.subgoals:
            # 使用曼哈顿距离作为启发式
            dist = abs(z - subgoal[0]) + abs(y - subgoal[1]) + abs(x - subgoal[2])
            distances[subgoal] = dist
        
        # 选择最近的子目标
        if distances:
            nearest_subgoal = min(distances, key=distances.get)
            return self.options[nearest_subgoal].get(state, None)
        
        return None
    
    def advance_curriculum(self, success_rate):
        """根据成功率推进课程"""
        if success_rate > 0.8 and self.current_stage < len(self.curriculum_stages) - 1:
            self.current_stage += 1
            stage = self.curriculum_stages[self.current_stage]
            
            # 更新参数
            self.max_steps = stage["max_steps"]
            self.epsilon = stage["epsilon"]
    
    def move_agent(self, state, action):
        z, y, x = state
        
        # 确保坐标是 Python 原生类型
        if hasattr(z, 'get'):
            z = z.get()
        if hasattr(y, 'get'):
            y = y.get()
        if hasattr(x, 'get'):
            x = x.get()
        
        if hasattr(z, 'item'):
            z = z.item()
        if hasattr(y, 'item'):
            y = y.item()
        if hasattr(x, 'item'):
            x = x.item()
        
        z, y, x = int(z), int(y), int(x)
        
        new_z, new_y, new_x = z, y, x
        
        if action == 0:  # 上
            new_y = max(0, y - 1)
        elif action == 1:  # 右
            new_x = min(self.maze_width - 1, x + 1)
        elif action == 2:  # 下
            new_y = min(self.maze_height - 1, y + 1)
        elif action == 3:  # 左
            new_x = max(0, x - 1)
        elif action == 4:  # 上升
            new_z = min(self.maze_depth - 1, z + 1)
        elif action == 5:  # 下降
            new_z = max(0, z - 1)
        
        # 检查是否是墙
        if self.maze_layout[new_z, new_y, new_x] == 1:
            return (z, y, x), True  # 撞墙，保持原位置
        
        return (new_z, new_y, new_x), False

    def reset_agent(self):
        start_pos = np.where(self.maze_layout == 4)
        return (start_pos[0][0], start_pos[1][0], start_pos[2][0])

    def run_episode(self):
        """运行一个训练回合（优化版本）"""
        agent_pos = self.reset_agent()
        self.current_pos = agent_pos
        
        total_reward = 0
        steps = 0
        terminated = False
        
        # 重置N-step缓冲区
        self.state_buffer.clear()
        self.action_buffer.clear()
        self.reward_buffer.clear()
        
        while not terminated and steps < self.max_steps:
            # 选择动作
            action = self.choose_action(agent_pos)
            
            # 执行动作
            new_pos, hit_wall = self.move_agent(agent_pos, action)
            self.current_pos = new_pos
            
            # 获取奖励
            z, y, x = new_pos
            cell_type = int(self.maze_layout[z, y, x]) if self.use_cuda else self.maze_layout[z, y, x]
            reward = self.get_reward(cell_type, agent_pos, action)
            
            # 添加好奇心奖励
            curiosity_reward = self.get_curiosity_reward(agent_pos, new_pos)
            reward += curiosity_reward
            
            total_reward += reward
            
            # 更新状态访问计数
            self.update_curiosity(agent_pos, new_pos)
            
            # 检查是否终止
            terminated = cell_type == 3 or cell_type == 2
            
            # 存储经验
            self.add_experience(agent_pos, action, reward, new_pos, terminated)
            
            # 添加到N-step缓冲区
            self.state_buffer.append(agent_pos)
            self.action_buffer.append(action)
            self.reward_buffer.append(reward)
            
            # 如果收集了n步经验或回合结束，进行更新
            if len(self.state_buffer) == self.n_step or terminated:
                # 计算n步回报
                n_step_return = 0
                for i in range(len(self.reward_buffer)):
                    n_step_return += (self.gamma ** i) * self.reward_buffer[i]
                
                if not terminated:
                    # 添加n步后的状态价值
                    next_z, next_y, next_x = new_pos
                    next_value = np.max((self.q_table[next_z, next_y, next_x, :] + 
                                       self.q_table2[next_z, next_y, next_x, :]) / 2)
                    n_step_return += (self.gamma ** self.n_step) * next_value
                
                # 更新第一个状态的Q值
                first_state = self.state_buffer[0]
                first_action = self.action_buffer[0]
                self.update_q_value_double(first_state, first_action, n_step_return, new_pos, terminated)
                
                # 清空缓冲区（保留最后一步）
                if len(self.state_buffer) > 1:
                    # 只保留最后一步
                    last_state = self.state_buffer[-1]
                    last_action = self.action_buffer[-1]
                    last_reward = self.reward_buffer[-1]
                    
                    self.state_buffer.clear()
                    self.action_buffer.clear()
                    self.reward_buffer.clear()
                    
                    self.state_buffer.append(last_state)
                    self.action_buffer.append(last_action)
                    self.reward_buffer.append(last_reward)
                else:
                    self.state_buffer.clear()
                    self.action_buffer.clear()
                    self.reward_buffer.clear()
            
            # 批量更新
            if self.priority_tree.n_entries >= self.batch_size:
                batch, weights, indices = self.sample_batch(self.batch_size)
                errors = []
                
                for experience, weight in zip(batch, weights):
                    state, action, reward, next_state, terminated = experience
                    
                    # 转换为整数索引
                    z, y, x = state
                    nz, ny, nx = next_state
                    
                    # 确保是标量值
                    if hasattr(z, 'get'):
                        z = z.get()
                    if hasattr(y, 'get'):
                        y = y.get()
                    if hasattr(x, 'get'):
                        x = x.get()
                    
                    if hasattr(z, 'item'):
                        z = z.item()
                    if hasattr(y, 'item'):
                        y = y.item()
                    if hasattr(x, 'item'):
                        x = x.item()
                    
                    if hasattr(nz, 'get'):
                        nz = nz.get()
                    if hasattr(ny, 'get'):
                        ny = ny.get()
                    if hasattr(nx, 'get'):
                        nx = nx.get()
                    
                    if hasattr(nz, 'item'):
                        nz = nz.item()
                    if hasattr(ny, 'item'):
                        ny = ny.item()
                    if hasattr(nx, 'item'):
                        nx = nx.item()
                    
                    # 转换为整数
                    z, y, x = int(z), int(y), int(x)
                    nz, ny, nx = int(nz), int(ny), int(nx)
                    
                    # 计算TD误差
                    old_value = (self.q_table[z, y, x, action] + self.q_table2[z, y, x, action]) / 2
                    
                    if terminated:
                        next_max = 0
                    else:
                        next_max = cp.max((self.q_table[nz, ny, nx, :] + 
                                         self.q_table2[nz, ny, nx, :]) / 2)
                    
                    td_error = reward + self.gamma * next_max - old_value
                    errors.append(td_error)
                    
                    # 更新Q值
                    visit_count = float(self.visit_counts[z, y, x]) if self.use_cuda else self.visit_counts[z, y, x]
                    dynamic_lr = self.lr / (1 + 0.01 * visit_count)
                    
                    if np.random.rand() < 0.5:
                        self.q_table[z, y, x, action] += dynamic_lr * td_error * weight
                    else:
                        self.q_table2[z, y, x, action] += dynamic_lr * td_error * weight
                
                # 更新优先级
                self.update_priorities(indices, errors)
            
            # 更新位置
            agent_pos = new_pos
            steps += 1
        
        # 更新训练统计
        self.episodes += 1
        self.total_rewards.append(total_reward)
        
        # 更新成功率统计
        self.total_episodes += 1
        self.current_episode_count += 1
        
        # 检查是否成功到达终点
        z, y, x = agent_pos
        cell_type = int(self.maze_layout[z, y, x]) if self.use_cuda else self.maze_layout[z, y, x]
        if cell_type == 3:  # 到达终点
            self.success_count += 1
            self.current_success_count += 1
        
        # 计算当前成功率（基于最近100个回合）
        recent_episodes = min(100, self.total_episodes)
        if recent_episodes > 0:
            recent_success = self.success_count - (self.total_episodes - recent_episodes)
            current_success_rate = (recent_success / recent_episodes) * 100
            self.success_rates.append(current_success_rate)
        
        # 推进课程
        recent_rewards = self.total_rewards[-100:] if len(self.total_rewards) >= 100 else self.total_rewards
        success_count = sum(1 for r in recent_rewards if r > 50)
        success_rate = (success_count / len(recent_rewards)) * 100 if recent_rewards else 0
        self.advance_curriculum(success_rate)
        
        return total_reward, terminated
    
    # 添加获取成功率的方法
    def get_success_rate(self, window_size=100):
        """获取成功率统计"""
        if self.total_episodes == 0:
            return 0.0
        
        # 计算指定窗口大小的成功率
        window = min(window_size, self.total_episodes)
        recent_success = self.success_count - (self.total_episodes - window)
        return (recent_success / window) * 100 if window > 0 else 0.0

    def get_current_training_success_rate(self):
        """获取当前训练周期的成功率"""
        if self.current_episode_count == 0:
            return 0.0
        return (self.current_success_count / self.current_episode_count) * 100

    def reset_training_stats(self):
        """重置当前训练统计（开始新训练时调用）"""
        self.current_success_count = 0
        self.current_episode_count = 0

    def test_model(self, num_episodes=1000, max_steps=100, progress_callback=None):
        """测试模型性能"""
        success_count = 0
        total_steps = 0
        total_rewards = []
        
        original_epsilon = self.epsilon
        self.epsilon = 0  # 测试时完全使用学到的策略
        
        for episode in range(num_episodes):
            if progress_callback:
                should_continue = progress_callback(episode, num_episodes)
                if should_continue is False:
                    # 恢复原始探索率并返回None表示测试被取消
                    self.epsilon = original_epsilon
                    return None
            
            agent_pos = self.reset_agent()
            episode_reward = 0
            steps = 0
            terminated = False
            
            while not terminated and steps < max_steps:
                # 选择动作（完全贪婪）
                action = self.choose_action(agent_pos)
                
                # 执行动作
                new_pos, hit_wall = self.move_agent(agent_pos, action)
                
                # 获取奖励
                z, y, x = new_pos
                cell_type = int(self.maze_layout[z, y, x]) if self.use_cuda else self.maze_layout[z, y, x]
                reward = self.get_reward(cell_type, agent_pos, action)
                episode_reward += reward
                
                # 检查是否终止
                terminated = cell_type == 3 or cell_type == 2
                
                # 更新位置
                agent_pos = new_pos
                steps += 1
            
            # 记录结果
            total_rewards.append(episode_reward)
            total_steps += steps
            
            # 检查是否成功到达终点
            if cell_type == 3:
                success_count += 1
        
        # 恢复原始探索率
        self.epsilon = original_epsilon
        
        # 计算统计数据
        success_rate = success_count / num_episodes * 100
        avg_steps = total_steps / num_episodes
        avg_reward = np.mean(total_rewards)
        
        return {
            'success_rate': success_rate,
            'avg_steps': avg_steps,
            'avg_reward': avg_reward,
            'total_tests': num_episodes,
            'success_count': success_count
        }

    def save_model(self, filename=None):
        """保存模型（优化版本）"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"maze_model_optimized_{timestamp}.json"
        
        q_table_cpu = cp.asnumpy(self.q_table) if self.use_cuda else self.q_table
        q_table2_cpu = cp.asnumpy(self.q_table2) if self.use_cuda else self.q_table2
        visit_counts_cpu = cp.asnumpy(self.visit_counts) if self.use_cuda else self.visit_counts
        action_visits_cpu = cp.asnumpy(self.action_visits) if self.use_cuda else self.action_visits
        maze_layout_cpu = cp.asnumpy(self.maze_layout) if self.use_cuda else self.maze_layout
        state_visitation_cpu = cp.asnumpy(self.state_visitation) if self.use_cuda else self.state_visitation
        
        model_data = {
            "q_table": q_table_cpu.tolist(),
            "q_table2": q_table2_cpu.tolist(),
            "visit_counts": visit_counts_cpu.tolist(),
            "action_visits": action_visits_cpu.tolist(),
            "episodes": self.episodes,
            "total_rewards": self.total_rewards,
            "epsilon": self.epsilon,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
            "maze_layout": maze_layout_cpu.tolist(),
            "maze_depth": self.maze_depth,
            "maze_height": self.maze_height,
            "maze_width": self.maze_width,
            "use_cuda": self.use_cuda,
            "reward_memory": {f"{k[0][0]},{k[0][1]},{k[0][2]},{k[1]}": v for k, v in self.reward_memory.items()},
            "state_visitation": state_visitation_cpu.tolist(),
            "current_stage": self.current_stage,
            "max_steps": self.max_steps,
            "subgoals": self.subgoals,
            "options": {f"{k[0]},{k[1]},{k[2]}": v for k, v in self.options.items()},
            "success_count": self.success_count,
            "total_episodes": self.total_episodes,
            "success_rates": self.success_rates,
        }
        
        with open(filename, 'w') as f:
            json.dump(model_data, f)
        
        return filename

    def load_model(self, filename):
        with open(filename, 'r') as f:
            model_data = json.load(f)
        
        self.maze_layout = self.xp.array(model_data["maze_layout"])
        self.maze_depth = model_data.get("maze_depth", self.maze_layout.shape[0])
        self.maze_height = model_data.get("maze_height", self.maze_layout.shape[1])
        self.maze_width = model_data.get("maze_width", self.maze_layout.shape[2])
        
        self.q_table = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width, 6))
        self.q_table2 = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width, 6))
        self.visit_counts = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width))
        self.action_visits = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width, 6))
        self.state_visitation = self.xp.zeros((self.maze_depth, self.maze_height, self.maze_width))
        
        # 现在加载保存的数据
        self.q_table = self.xp.array(model_data["q_table"])
        self.q_table2 = self.xp.array(model_data.get("q_table2", np.zeros_like(model_data["q_table"])))
        self.visit_counts = self.xp.array(model_data["visit_counts"])
        self.action_visits = self.xp.array(model_data.get("action_visits", np.zeros_like(model_data["visit_counts"])))
        self.episodes = model_data["episodes"]
        self.total_rewards = model_data["total_rewards"]
        self.epsilon = model_data["epsilon"]
        self.lr = model_data["lr"]
        self.gamma = model_data["gamma"]
        self.epsilon_decay = model_data["epsilon_decay"]
        self.epsilon_min = model_data["epsilon_min"]
        self.use_cuda = model_data.get("use_cuda", False)
        self.state_visitation = self.xp.array(model_data.get("state_visitation", np.zeros_like(model_data["visit_counts"])))
        self.current_stage = model_data.get("current_stage", 0)
        self.max_steps = model_data.get("max_steps", 100)
        # 加载成功率统计
        self.success_count = model_data.get("success_count", 0)
        self.total_episodes = model_data.get("total_episodes", 0)
        self.success_rates = model_data.get("success_rates", [])
            
        # 加载子目标和选项
        self.subgoals = model_data.get("subgoals", [])
        options_data = model_data.get("options", {})
        self.options = {}
        for k, v in options_data.items():
            parts = k.split(',')
            state = (int(parts[0]), int(parts[1]), int(parts[2]))
            self.options[state] = v
        
        reward_memory = model_data.get("reward_memory", {})
        self.reward_memory = {}
        for k, v in reward_memory.items():
            parts = k.split(',')
            state = (int(parts[0]), int(parts[1]), int(parts[2]))
            action = int(parts[3])
            self.reward_memory[(state, action)] = v
        
        return True

    def get_stats(self):
        return {
            "episodes": self.episodes,
            "epsilon": self.epsilon,
            "last_reward": self.total_rewards[-1] if self.total_rewards else 0,
            "avg_reward": np.mean(self.total_rewards[-10:]) if len(self.total_rewards) >= 10 else 0,
            "max_reward": np.max(self.total_rewards) if self.total_rewards else 0,
            "current_stage": self.current_stage,
            "max_steps": self.max_steps,
            "success_rate": self.get_success_rate(100),  # 添加成功率
            "training_success_rate": self.get_current_training_success_rate(),  # 当前训练成功率
        }