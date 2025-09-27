import sys
import os
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QSlider, QSpinBox, QDoubleSpinBox, 
                             QGroupBox, QFileDialog, QMessageBox, QProgressBar, QTextEdit,
                             QSizePolicy, QSplitter, QFrame, QScrollArea, QProgressDialog,
                             QGridLayout, QTabWidget, QListWidget, QListWidgetItem, QCheckBox,
                             QLineEdit, QToolButton, QDialog, QDialogButtonBox, QComboBox)
from PyQt5.QtCore import Qt, QTimer, QSize, QDir, pyqtSignal
from PyQt5.QtGui import QPainter, QColor, QPen, QFont, QPalette, QFontDatabase, QIcon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib
import time

import matplotlib.pyplot as plt
matplotlib.rcParams['backend'] = 'Qt5Agg'
matplotlib.rcParams['webagg.port'] = 8988
matplotlib.rcParams['webagg.open_in_browser'] = False
matplotlib.rcParams['webagg.port_retries'] = 50

matplotlib.rcParams['figure.max_open_warning'] = 0
matplotlib.rcParams['axes.autolimit_mode'] = 'round_numbers'
matplotlib.rcParams['axes.xmargin'] = 0
matplotlib.rcParams['axes.ymargin'] = 0

# 尝试启用硬件加速
try:
    matplotlib.rcParams['backend.qt5'] = 'PyQt5'
    matplotlib.rcParams['backend.qt5'] = 'PySide2'
    matplotlib.rcParams['backend.qt5.opengl'] = True
except:
    pass
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib import font_manager as fm
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches

from rl_core import QLearningAgent

class Maze3DWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(600, 600)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # 创建matplotlib图形
        self.figure = Figure(figsize=(8, 8))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111, projection='3d')
        
        # 布局
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        
        # 初始化变量
        self.agent = None
        self.agent_pos = None
        self.goal = None
        
        # 保存视角状态
        self.view_elev = 20
        self.view_azim = 45
        
        self.render_cache = {}
        self.static_objects = None  # 缓存静态对象
        self.dynamic_objects = []   # 动态对象列表
        self.last_maze_hash = None  # 迷宫布局哈希
        self.use_fast_render = True  # 快速渲染模式
        
        
    def set_maze_data(self, maze_layout, agent_pos, goal):
        self.agent = QLearningAgent()
        self.agent.maze_layout = maze_layout
        self.agent_pos = agent_pos
        self.goal = goal
        self.render_3d_maze()
        
    def update_agent(self, agent, agent_pos):
        """更新智能体和迷宫数据"""
        self.agent = agent
        self.agent_pos = agent_pos
        # 确保goal也被正确设置
        goal_pos = np.where(self.agent.maze_layout == 3)
        if len(goal_pos[0]) > 0:
            self.goal = (goal_pos[0][0], goal_pos[1][0], goal_pos[2][0])
        else:
            self.goal = None
        self.render_3d_maze()
    
    def update_plot(self):
        """更新3D图表显示"""
        self.render_3d_maze()
        
    def render_3d_maze(self):
        """优化的3D迷宫渲染"""
        if not hasattr(self, 'agent') or self.agent is None:
            return
            
        # 保存当前视角
        if hasattr(self.ax, 'elev') and hasattr(self.ax, 'azim'):
            self.view_elev = self.ax.elev
            self.view_azim = self.ax.azim
        
        current_maze_hash = hash(self.agent.maze_layout.tobytes())
        maze_changed = self.last_maze_hash != current_maze_hash
        
        if maze_changed or self.static_objects is None:
            # 迷宫布局改变，需要重新渲染静态对象
            self.ax.clear()
            self._render_static_objects()
            self.last_maze_hash = current_maze_hash
        else:
            # 只清除动态对象
            self._clear_dynamic_objects()
        
        # 渲染动态对象（智能体和目标）
        self._render_dynamic_objects()
        
        # 设置坐标轴（只在迷宫改变时设置）
        if maze_changed:
            self._setup_axes()
        
        # 恢复视角
        self.ax.view_init(elev=self.view_elev, azim=self.view_azim)
        
        if hasattr(self.canvas, 'blit'):
            self.canvas.blit(self.ax.bbox)
        else:
            self.canvas.draw_idle()  # 使用draw_idle而不是draw
    
    def _render_static_objects(self):
        """渲染静态对象（墙壁、路径等）"""
        colors = {
            0: 'white',    # 路径
            1: 'black',    # 墙壁
            2: 'green',    # 起点
            3: 'red',      # 终点
            4: 'blue',     # 特殊点
        }
        
        for z in range(self.agent.maze_layout.shape[0]):
            for y in range(self.agent.maze_layout.shape[1]):
                for x in range(self.agent.maze_layout.shape[2]):
                    cell_type = self.agent.maze_layout[z, y, x]
                    
                    if hasattr(cell_type, 'get'):  # CuPy array
                        cell_type = cell_type.get()
                    if hasattr(cell_type, 'item'):  # NumPy scalar
                        cell_type = cell_type.item()
                    
                    color = colors.get(cell_type, 'white')
        
        if not hasattr(self, 'agent') or self.agent is None:
            return
        all_faces = []
        all_colors = []
        
        colors = {
            0: 'lightblue',    # 空地
            1: 'gray',         # 墙
            2: 'red',          # 陷阱
            3: 'green',        # 终点
            4: 'yellow'        # 起点
        }
        
        for z in range(self.agent.maze_depth):
            for y in range(self.agent.maze_height):
                for x in range(self.agent.maze_width):
                    cell_type = self.agent.maze_layout[z, y, x]
                    
                    if hasattr(cell_type, 'get'):  # CuPy array
                        cell_type = cell_type.get()
                    if hasattr(cell_type, 'item'):  # NumPy scalar
                        cell_type = cell_type.item()
                    
                    color = colors.get(cell_type, 'white')
                    
                    # 获取立方体面
                    faces = self._get_cube_faces(x, y, z)
                    
                    # 根据类型设置透明度
                    alpha = 0.2 if cell_type == 0 else 0.7
                    if cell_type == 1:  # 墙
                        alpha = 0.9
                    
                    # 添加到批量列表
                    all_faces.extend(faces)
                    all_colors.extend([color] * len(faces))
        
        if all_faces:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            poly = Poly3DCollection(all_faces, alpha=0.6, linewidths=0.3, edgecolors='black')
            poly.set_facecolors(all_colors)
            self.static_objects = self.ax.add_collection3d(poly)
    
    def _render_dynamic_objects(self):
        """渲染动态对象（智能体）"""
        if self.agent_pos is not None:
            agent_z, agent_y, agent_x = self.agent_pos
        
            # 确保坐标是标量值
            if hasattr(agent_x, 'get'):  # Check if it's a CuPy array
                agent_x = agent_x.get()
            if hasattr(agent_y, 'get'):
                agent_y = agent_y.get()
            if hasattr(agent_z, 'get'):
                agent_z = agent_z.get()
            
            # 确保坐标是标量值
            if hasattr(agent_x, 'item'):
                agent_x = agent_x.item()
            if hasattr(agent_y, 'item'):
                agent_y = agent_y.item()
            if hasattr(agent_z, 'item'):
                agent_z = agent_z.item()
            
            agent_scatter = self.ax.scatter([agent_x + 0.5], [agent_y + 0.5], [agent_z + 0.5], 
                          c='blue', s=1000, marker='o', alpha=1.0, zorder=10)
            self.dynamic_objects.append(agent_scatter)
            
            # 添加智能体标签
            agent_text = self.ax.text(agent_x + 0.5, agent_y + 0.5, agent_z + 0.5 + 0.3, 
                        'Agent', fontsize=10, ha='center', zorder=11)
            self.dynamic_objects.append(agent_text)
    
        # 渲染终点
        if self.goal is not None:
            goal_z, goal_y, goal_x = self.goal
        
            # 确保坐标是标量值
            if hasattr(goal_x, 'get'):  # Check if it's a CuPy array
                goal_x = goal_x.get()
            if hasattr(goal_y, 'get'):
                goal_y = goal_y.get()
            if hasattr(goal_z, 'get'):
                goal_z = goal_z.get()
        
            # 确保坐标是标量值
            if hasattr(goal_x, 'item'):
                goal_x = goal_x.item()
            if hasattr(goal_y, 'item'):
                goal_y = goal_y.item()
            if hasattr(goal_z, 'item'):
                goal_z = goal_z.item()
        
            goal_scatter = self.ax.scatter([goal_x + 0.5], [goal_y + 0.5], [goal_z + 0.5], 
                          c='green', s=1000, marker='*', alpha=1.0, zorder=10)
            self.dynamic_objects.append(goal_scatter)
        
            # 添加终点标签
            goal_text = self.ax.text(goal_x + 0.5, goal_y + 0.5, goal_z + 0.5 + 0.3, 
                        'Goal', fontsize=10, ha='center', zorder=11)
            self.dynamic_objects.append(goal_text)
    
    def _clear_dynamic_objects(self):
        """清除动态对象"""
        for obj in self.dynamic_objects:
            if hasattr(obj, 'remove'):
                obj.remove()
        self.dynamic_objects = []
    
    def _setup_axes(self):
        """设置坐标轴"""
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z (Layer)')
        
        # 设置坐标轴范围
        self.ax.set_xlim(0, self.agent.maze_width)
        self.ax.set_ylim(0, self.agent.maze_height)
        self.ax.set_zlim(0, self.agent.maze_depth)
        
        # 动态调整3D视图比例，确保各维度按实际比例显示
        try:
            self.ax.set_box_aspect([self.agent.maze_width, self.agent.maze_height, self.agent.maze_depth])
        except AttributeError:
            # 兼容旧版Matplotlib
            pass
        
        # 设置标题
        self.ax.set_title('3D Maze Visualization (Optimized)', fontsize=14, fontweight='bold')
    
    def _get_cube_faces(self, x, y, z):
        """获取立方体的面（优化版本）"""
        vertices = np.array([
            [x, y, z], [x+1, y, z], [x+1, y+1, z], [x, y+1, z],
            [x, y, z+1], [x+1, y, z+1], [x+1, y+1, z+1], [x, y+1, z+1]
        ])
        
        # 定义立方体的6个面
        faces = [
            [vertices[0], vertices[1], vertices[2], vertices[3]],  # 底面
            [vertices[4], vertices[5], vertices[6], vertices[7]],  # 顶面
            [vertices[0], vertices[1], vertices[5], vertices[4]],  # 前面
            [vertices[2], vertices[3], vertices[7], vertices[6]],  # 后面
            [vertices[1], vertices[2], vertices[6], vertices[5]],  # 右面
            [vertices[0], vertices[3], vertices[7], vertices[4]]   # 左面
        ]
        
        return faces

        
class MazeWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell_size = 70
        self.setMinimumSize(400, 400)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.current_layer = 0  # 当前显示的层
        
    def set_current_layer(self, layer):
        """设置当前显示的层"""
        self.current_layer = layer
        if hasattr(self, 'agent'):
            self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 绘制背景
        painter.fillRect(self.rect(), QColor(240, 240, 240))
        
        # 如果没有设置agent，则不绘制
        if not hasattr(self, 'agent') or not hasattr(self, 'agent_pos'):
            return
        
        # 计算合适的单元格大小，使迷宫适应窗口
        max_width = self.width() - 40  # 留出边距
        max_height = self.height() - 40
        
        cell_width = max_width / self.agent.maze_width
        cell_height = max_height / self.agent.maze_height
        self.cell_size = min(cell_width, cell_height, 70)  # 限制最大单元格大小
        
        # 计算偏移量使迷宫居中
        width = self.agent.maze_width * self.cell_size
        height = self.agent.maze_height * self.cell_size
        x_offset = (self.width() - width) // 2
        y_offset = (self.height() - height) // 2
        
        z = self.current_layer
        for y in range(self.agent.maze_height):
            for x in range(self.agent.maze_width):
                rect_x = x_offset + x * self.cell_size
                rect_y = y_offset + y * self.cell_size
                
                # 绘制单元格背景
                cell_type = self.agent.maze_layout[z, y, x]
                if cell_type == 0:  # 空地
                    color = QColor(173, 216, 230)  # 浅蓝色
                elif cell_type == 1:  # 墙
                    color = QColor(200, 200, 200)  # 灰色
                elif cell_type == 2:  # 陷阱
                    color = QColor(255, 0, 0)      # 红色
                elif cell_type == 3:  # 终点
                    color = QColor(0, 255, 0)      # 绿色
                elif cell_type == 4:  # 起点
                    color = QColor(255, 255, 0)    # 黄色
                
                painter.fillRect(rect_x, rect_y, self.cell_size, self.cell_size, color)
                
                # 绘制单元格边框
                painter.setPen(QPen(Qt.black, 1))
                painter.drawRect(rect_x, rect_y, self.cell_size, self.cell_size)
                
                # 绘制坐标（只在单元格足够大时显示）
                if self.cell_size > 30:
                    painter.setPen(QPen(Qt.black, 1))
                    painter.drawText(rect_x + 5, rect_y + 15, f"{z},{y},{x}")
                
                if self.cell_size > 40:
                    max_q = np.max(self.agent.q_table) if np.max(self.agent.q_table) > 0 else 1
                    min_q = np.min(self.agent.q_table) if np.min(self.agent.q_table) < 0 else -1
                    q_range = max_q - min_q if max_q != min_q else 1
                    
                    center_x = rect_x + self.cell_size // 2
                    center_y = rect_y + self.cell_size // 2
                    
                    for action in range(6):  # 现在有6个动作
                        q_value = self.agent.q_table[z, y, x, action]
                        
                        # 计算颜色强度
                        if q_range > 0:
                            intensity = int(255 * (q_value - min_q) / q_range)
                        else:
                            intensity = 128
                        
                        color = QColor(0, 0, max(50, min(255, intensity)))
                        painter.setPen(QPen(color, 2))
                        
                        arrow_length = self.cell_size // 3
                        if action == 0:  # 上
                            painter.drawLine(center_x, center_y, center_x, center_y - arrow_length)
                            painter.drawLine(center_x, center_y - arrow_length, center_x - 5, center_y - arrow_length + 10)
                            painter.drawLine(center_x, center_y - arrow_length, center_x + 5, center_y - arrow_length + 10)
                        elif action == 1:  # 右
                            painter.drawLine(center_x, center_y, center_x + arrow_length, center_y)
                            painter.drawLine(center_x + arrow_length, center_y, center_x + arrow_length - 10, center_y - 5)
                            painter.drawLine(center_x + arrow_length, center_y, center_x + arrow_length - 10, center_y + 5)
                        elif action == 2:  # 下
                            painter.drawLine(center_x, center_y, center_x, center_y + arrow_length)
                            painter.drawLine(center_x, center_y + arrow_length, center_x - 5, center_y + arrow_length - 10)
                            painter.drawLine(center_x, center_y + arrow_length, center_x + 5, center_y + arrow_length - 10)
                        elif action == 3:  # 左
                            painter.drawLine(center_x, center_y, center_x - arrow_length, center_y)
                            painter.drawLine(center_x - arrow_length, center_y, center_x - arrow_length + 10, center_y - 5)
                            painter.drawLine(center_x - arrow_length, center_y, center_x - arrow_length + 10, center_y + 5)
                        elif action == 4:  # 上升 (用圆圈表示)
                            painter.drawEllipse(center_x - arrow_length//2, center_y - arrow_length//2, arrow_length, arrow_length)
                            painter.drawText(center_x - 5, center_y + 5, "↑")
                        elif action == 5:  # 下降 (用圆圈表示)
                            painter.drawEllipse(center_x - arrow_length//2, center_y - arrow_length//2, arrow_length, arrow_length)
                            painter.drawText(center_x - 5, center_y + 5, "↓")
        
        agent_z, agent_y, agent_x = self.agent_pos
        if agent_z == self.current_layer:
            agent_x = x_offset + agent_x * self.cell_size + self.cell_size // 4
            agent_y = y_offset + agent_y * self.cell_size + self.cell_size // 4
            
            painter.setPen(QPen(Qt.blue, 2))
            painter.setBrush(QColor(0, 120, 255))
            painter.drawEllipse(agent_x, agent_y, self.cell_size // 2, self.cell_size // 2)
            
            # 绘制眼睛（只在单元格足够大时显示）
            if self.cell_size > 40:
                painter.setBrush(Qt.white)
                painter.drawEllipse(agent_x + 10, agent_y + 10, 8, 8)
                painter.drawEllipse(agent_x + self.cell_size // 2 - 18, agent_y + 10, 8, 8)
                painter.setBrush(Qt.black)
                painter.drawEllipse(agent_x + 12, agent_y + 12, 4, 4)
                painter.drawEllipse(agent_x + self.cell_size // 2 - 16, agent_y + 12, 4, 4)
        else:
            indicator_x = x_offset + self.agent.maze_width * self.cell_size - 20
            indicator_y = y_offset + 10
            
            painter.setPen(QPen(Qt.blue, 2))
            painter.setBrush(QColor(0, 120, 255, 150))
            painter.drawEllipse(indicator_x, indicator_y, 15, 15)
            
            if agent_z > self.current_layer:
                painter.drawText(indicator_x - 30, indicator_y + 10, f"↑层{agent_z}")
            else:
                painter.drawText(indicator_x - 30, indicator_y + 10, f"↓层{agent_z}")
    
    def update_agent(self, agent, agent_pos):
        self.agent = agent
        self.agent_pos = agent_pos
        self.update()

class EditableMazeWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell_size = 50
        self.setMinimumSize(400, 400)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.current_layer = 0  # 当前编辑的层
        
        # 3D迷宫布局
        self.maze_layout = np.array([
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
                [0, 0, 0, 3]
            ]
        ])
        self.maze_depth = 3
        self.maze_height = 4
        self.maze_width = 4
        
    def set_current_layer(self, layer):
        """设置当前编辑的层"""
        self.current_layer = layer
        self.update()
        
    def set_maze_layout(self, maze_layout):
        """设置迷宫布局"""
        self.maze_layout = maze_layout
        self.maze_depth, self.maze_height, self.maze_width = maze_layout.shape
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 绘制背景
        painter.fillRect(self.rect(), QColor(240, 240, 240))
        
        # 计算偏移量使迷宫居中
        width = self.maze_width * self.cell_size
        height = self.maze_height * self.cell_size
        x_offset = (self.width() - width) // 2
        y_offset = (self.height() - height) // 2
        
        z = self.current_layer
        for y in range(self.maze_height):
            for x in range(self.maze_width):
                rect_x = x_offset + x * self.cell_size
                rect_y = y_offset + y * self.cell_size
                
                # 绘制单元格背景
                cell_type = self.maze_layout[z, y, x]
                if cell_type == 0:  # 空地
                    color = QColor(173, 216, 230)  # 浅蓝色
                elif cell_type == 1:  # 墙
                    color = QColor(200, 200, 200)  # 灰色
                elif cell_type == 2:  # 陷阱
                    color = QColor(255, 0, 0)      # 红色
                elif cell_type == 3:  # 终点
                    color = QColor(0, 255, 0)      # 绿色
                elif cell_type == 4:  # 起点
                    color = QColor(255, 255, 0)    # 黄色
                
                painter.fillRect(rect_x, rect_y, self.cell_size, self.cell_size, color)
                
                # 绘制单元格边框
                painter.setPen(QPen(Qt.black, 1))
                painter.drawRect(rect_x, rect_y, self.cell_size, self.cell_size)
                
                # 绘制坐标
                painter.setPen(QPen(Qt.black, 1))
                painter.drawText(rect_x + 5, rect_y + 15, f"{z},{y},{x}")
                
                # 绘制元素类型
                type_names = ["空地", "墙", "陷阱", "终点", "起点"]
                painter.drawText(rect_x + 5, rect_y + 30, type_names[cell_type])
    
    def mousePressEvent(self, event):
        width = self.maze_width * self.cell_size
        height = self.maze_height * self.cell_size
        x_offset = (self.width() - width) // 2
        y_offset = (self.height() - height) // 2
        
        x = (event.x() - x_offset) // self.cell_size
        y = (event.y() - y_offset) // self.cell_size
        
        if 0 <= x < self.maze_width and 0 <= y < self.maze_height:
            z = self.current_layer
            # 循环切换单元格类型
            current_type = self.maze_layout[z, y, x]
            new_type = (current_type + 1) % 5
            
            if new_type == 3:  # 新终点
                # 移除所有层的旧终点
                end_pos = np.where(self.maze_layout == 3)
                for i in range(len(end_pos[0])):
                    self.maze_layout[end_pos[0][i], end_pos[1][i], end_pos[2][i]] = 0
            elif new_type == 4:  # 新起点
                # 移除所有层的旧起点
                start_pos = np.where(self.maze_layout == 4)
                for i in range(len(start_pos[0])):
                    self.maze_layout[start_pos[0][i], start_pos[1][i], start_pos[2][i]] = 0
            
            self.maze_layout[z, y, x] = new_type
            self.update()
    
    def resize_maze(self, depth, height, width):
        new_layout = np.zeros((depth, height, width), dtype=int)
        
        # 复制旧迷宫内容
        min_depth = min(depth, self.maze_depth)
        min_height = min(height, self.maze_height)
        min_width = min(width, self.maze_width)
        
        for z in range(min_depth):
            for y in range(min_height):
                for x in range(min_width):
                    new_layout[z, y, x] = self.maze_layout[z, y, x]
        
        # 确保至少有一个起点和终点
        if np.count_nonzero(new_layout == 4) == 0:  # 没有起点
            new_layout[0, 0, 0] = 4
        if np.count_nonzero(new_layout == 3) == 0:  # 没有终点
            new_layout[depth-1, height-1, width-1] = 3
        
        self.maze_layout = new_layout
        self.maze_depth = depth
        self.maze_height = height
        self.maze_width = width
        self.update()

class RewardPlot(FigureCanvas):
    def __init__(self, parent=None):
        plt.style.use('seaborn-v0_8')
        self.fig, self.ax = plt.subplots(figsize=(5, 3))
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ax.set_title('Reward Curve')
        self.ax.set_xlabel('Episode')
        self.ax.set_ylabel('Reward')
        self.line, = self.ax.plot([], [], 'b-', linewidth=1)
        self.fig.tight_layout()
    
    def update_plot(self, rewards):
        x = range(1, len(rewards) + 1)
        self.line.set_data(x, rewards)
        self.ax.relim()
        self.ax.autoscale_view()
        self.draw()

class ScrollableRewardPlot(QWidget):
    """可滚动的奖励图表容器"""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # 创建滚动区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # 创建奖励图表
        self.reward_plot = RewardPlot()
        self.scroll_area.setWidget(self.reward_plot)
        
        layout.addWidget(self.scroll_area)
        
    def update_plot(self, rewards):
        self.reward_plot.update_plot(rewards)
        
        # 根据数据量调整图表大小
        if len(rewards) > 50:
            # 数据点多时增加图表宽度
            width = min(800, 200 + len(rewards) * 5)  # 限制最大宽度
            self.reward_plot.setMinimumWidth(width)
        else:
            # 数据点少时恢复默认大小
            self.reward_plot.setMinimumWidth(400)

class StatusDashboard(QWidget):
    # 在StatusDashboard类中添加新的状态卡片
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QGridLayout(self)
        layout.setSpacing(10)
        
        # 创建状态卡片
        self.episodes_card = self.create_status_card("回合", "0")
        self.epsilon_card = self.create_status_card("探索率", "1.000")
        self.last_reward_card = self.create_status_card("最近奖励", "0.00")
        self.avg_reward_card = self.create_status_card("平均奖励", "0.00")
        self.max_reward_card = self.create_status_card("最高奖励", "0.00")
        self.success_rate_card = self.create_status_card("成功率", "0.00%")
        self.stage_card = self.create_status_card("课程阶段", "1/4")
        self.steps_card = self.create_status_card("最大步数", "100")
        
        # 添加到布局
        layout.addWidget(self.episodes_card, 0, 0)
        layout.addWidget(self.epsilon_card, 0, 1)
        layout.addWidget(self.last_reward_card, 0, 2)
        layout.addWidget(self.avg_reward_card, 1, 0)
        layout.addWidget(self.max_reward_card, 1, 1)
        layout.addWidget(self.success_rate_card, 1, 2)
        layout.addWidget(self.stage_card, 2, 0)
        layout.addWidget(self.steps_card, 2, 1)
        
        # 设置样式
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
                background-color: #f8f8f8;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #555555;
            }
            QLabel {
                font-size: 14px;
                color: #333333;
            }
            QLabel#valueLabel {
                font-size: 18px;
                font-weight: bold;
                color: #2c3e50;
            }
        """)
        
    def create_status_card(self, title, initial_value):
        """创建状态卡片"""
        group_box = QGroupBox(title)
        layout = QVBoxLayout(group_box)
        
        value_label = QLabel(initial_value)
        value_label.setObjectName("valueLabel")
        value_label.setAlignment(Qt.AlignCenter)
        
        layout.addWidget(value_label)
        return group_box

    def update_stats(self, stats):
        # 确保所有标签都存在
        if not hasattr(self, 'episodes_card'):
            return
            
        self.episodes_card.findChild(QLabel).setText(str(stats['episodes']))
        self.epsilon_card.findChild(QLabel).setText(f"{stats['epsilon']:.3f}")
        self.last_reward_card.findChild(QLabel).setText(f"{stats['last_reward']:.2f}")
        self.avg_reward_card.findChild(QLabel).setText(f"{stats['avg_reward']:.2f}")
        self.max_reward_card.findChild(QLabel).setText(f"{stats['max_reward']:.2f}")
        
        # 确保成功率卡片存在并更新
        if hasattr(self, 'success_rate_card'):
            success_rate = stats.get('success_rate', 0)
            self.success_rate_card.findChild(QLabel).setText(f"{success_rate:.2f}%")
        
        self.stage_card.findChild(QLabel).setText(f"{stats.get('current_stage', 0) + 1}/4")
        self.steps_card.findChild(QLabel).setText(str(stats.get('max_steps', 100)))

class ModelBrowser(QWidget):
    def __init__(self, main_window=None):  # 修改这里，接收主窗口引用
        super().__init__()
        self.main_window = main_window  # 保存主窗口引用
        self.model_dirs = [".", "./models"]
        self.model_files = []
        
        layout = QVBoxLayout(self)
        
        # 刷新按钮
        refresh_layout = QHBoxLayout()
        self.refresh_button = QPushButton("刷新模型列表")
        self.refresh_button.clicked.connect(self.refresh_model_list)
        refresh_layout.addWidget(self.refresh_button)
        refresh_layout.addStretch()
        layout.addLayout(refresh_layout)
        
        # 模型列表
        self.model_list = QListWidget()
        self.model_list.setSelectionMode(QListWidget.MultiSelection)
        layout.addWidget(self.model_list)
        
        test_episodes_layout = QHBoxLayout()
        test_episodes_layout.addWidget(QLabel("测试次数:"))
        self.test_episodes_spinbox = QSpinBox()
        self.test_episodes_spinbox.setRange(1, 10000)
        self.test_episodes_spinbox.setValue(1000)
        self.test_episodes_spinbox.setSuffix(" 次")
        test_episodes_layout.addWidget(self.test_episodes_spinbox)
        test_episodes_layout.addStretch()
        layout.addLayout(test_episodes_layout)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        self.load_button = QPushButton("加载选中模型")
        self.load_button.clicked.connect(self.load_selected_models)
        button_layout.addWidget(self.load_button)
        
        self.test_button = QPushButton("测试选中模型")
        self.test_button.clicked.connect(self.test_selected_models)
        button_layout.addWidget(self.test_button)
        
        layout.addLayout(button_layout)
        
        # 初始刷新
        self.refresh_model_list()
        
    def test_selected_models(self):
        """测试选中的模型"""
        selected_items = self.model_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要测试的模型")
            return
        
        test_episodes = self.test_episodes_spinbox.value()
        
        # 获取选中的模型路径
        model_paths = [item.data(Qt.UserRole) for item in selected_items]
        
        # 显示测试进度对话框
        progress_dialog = QProgressDialog("正在运行测试...", "取消", 0, 100, self)
        progress_dialog.setWindowTitle("测试进度")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setAutoClose(True)
        progress_dialog.setMinimumDuration(0)  # 立即显示对话框
        progress_dialog.show()
        
        results = []
        for model_idx, model_path in enumerate(model_paths):
            model_progress_base = int((model_idx / len(model_paths)) * 100)
            progress_dialog.setLabelText(f"正在测试: {os.path.basename(model_path)} ({test_episodes}次)")
            QApplication.processEvents()
            
            if progress_dialog.wasCanceled():
                return
            
            # 加载模型
            agent = QLearningAgent()
            try:
                agent.load_model(model_path)
                
                def update_progress(current_episode, total_episodes):
                    if progress_dialog.wasCanceled():
                        return False
                    
                    # 计算当前模型内的进度
                    episode_progress = int((current_episode / total_episodes) * (100 / len(model_paths)))
                    total_progress = model_progress_base + episode_progress
                    
                    progress_dialog.setValue(min(99, total_progress))  # 避免达到100%过早
                    
                    # 实时更新成功率显示
                    current_success_rate = agent.get_success_rate()
                    progress_dialog.setLabelText(
                        f"测试 {os.path.basename(model_path)}: {current_episode}/{total_episodes} 次\n"
                        f"当前成功率: {current_success_rate:.2f}%"
                    )
                    QApplication.processEvents()
                    return True
                
                test_results = agent.test_model(num_episodes=test_episodes, progress_callback=update_progress)
                if test_results is None:  # 测试被取消
                    return
                    
                test_results['model_name'] = os.path.basename(model_path)
                test_results['test_episodes'] = test_episodes
                results.append(test_results)
                
                # 更新主窗口的成功率显示（如果测试的是当前模型）
                if model_path == getattr(self.main_window, 'current_model_path', None):
                    self.main_window.update_stats()
                    
            except Exception as e:
                QMessageBox.warning(self, "错误", f"加载模型 {model_path} 时出错: {str(e)}")
        
        progress_dialog.setValue(100)  # 确保进度条完成
        progress_dialog.close()
        
        # 显示测试结果
        if results:
            result_text = "测试结果:\n\n"
            for result in results:
                result_text += f"模型: {result['model_name']}\n"
                result_text += f"测试次数: {result['test_episodes']}\n"
                result_text += f"成功率: {result['success_rate']:.2f}%\n"
                result_text += f"平均步数: {result['avg_steps']:.2f}\n"
                result_text += f"平均奖励: {result['avg_reward']:.2f}\n"
                result_text += f"成功次数: {result['success_count']}/{result['total_tests']}\n\n"
            
            # 在消息框中显示结果，同时更新UI
            QMessageBox.information(self, "测试结果", result_text)
            
            # 如果只测试了一个模型，更新主界面显示
            if len(results) == 1 and hasattr(self.main_window, 'update_stats'):
                self.main_window.update_stats()
    
    def showEvent(self, event):
        """当选项卡显示时自动刷新模型列表"""
        super().showEvent(event)
        self.refresh_model_list()
    
    def load_selected_models(self):
        """加载选中的模型"""
        selected_items = self.model_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择至少一个模型文件")
            return
        
        # 只加载第一个选中的模型
        model_path = selected_items[0].data(Qt.UserRole)
        self.main_window.load_model_file(model_path)  # 使用保存的主窗口引用
    
    def refresh_model_list(self):
        """刷新模型文件列表"""
        self.model_list.clear()
        self.model_files = []
        
        # 确保models目录存在
        for model_dir in self.model_dirs:
            if model_dir != "." and not os.path.exists(model_dir):
                os.makedirs(model_dir)
        
        # 扫描所有模型目录
        for model_dir in self.model_dirs:
            if os.path.exists(model_dir):
                for file in os.listdir(model_dir):
                    if file.endswith(".json"):
                        full_path = os.path.join(model_dir, file)
                        self.model_files.append(full_path)
                        
                        # 添加到列表
                        item = QListWidgetItem(file)
                        item.setData(Qt.UserRole, full_path)
                        self.model_list.addItem(item)
    
    
    def test_selected_models(self):
        """测试选中的模型"""
        selected_items = self.model_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要测试的模型")
            return
        
        test_episodes = self.test_episodes_spinbox.value()
        
        # 获取选中的模型路径
        model_paths = [item.data(Qt.UserRole) for item in selected_items]
        
        # 显示测试进度对话框
        progress_dialog = QProgressDialog("正在运行测试...", "取消", 0, 100, self)
        progress_dialog.setWindowTitle("测试进度")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setAutoClose(True)
        progress_dialog.setMinimumDuration(0)  # 立即显示对话框
        progress_dialog.show()
        
        results = []
        for model_idx, model_path in enumerate(model_paths):
            model_progress_base = int((model_idx / len(model_paths)) * 100)
            progress_dialog.setLabelText(f"正在测试: {os.path.basename(model_path)} ({test_episodes}次)")
            QApplication.processEvents()
            
            if progress_dialog.wasCanceled():
                return
            
            # 加载模型
            agent = QLearningAgent()
            try:
                agent.load_model(model_path)
                
                def update_progress(current_episode, total_episodes):
                    if progress_dialog.wasCanceled():
                        return False
                    
                    # 计算当前模型内的进度
                    episode_progress = int((current_episode / total_episodes) * (100 / len(model_paths)))
                    total_progress = model_progress_base + episode_progress
                    
                    progress_dialog.setValue(min(99, total_progress))  # 避免达到100%过早
                    progress_dialog.setLabelText(f"测试 {os.path.basename(model_path)}: {current_episode}/{total_episodes} 次")
                    QApplication.processEvents()
                    return True
                
                test_results = agent.test_model(num_episodes=test_episodes, progress_callback=update_progress)
                if test_results is None:  # 测试被取消
                    return
                    
                test_results['model_name'] = os.path.basename(model_path)
                test_results['test_episodes'] = test_episodes
                results.append(test_results)
            except Exception as e:
                QMessageBox.warning(self, "错误", f"加载模型 {model_path} 时出错: {str(e)}")
        
        progress_dialog.setValue(100)  # 确保进度条完成
        progress_dialog.close()
        
        # 显示测试结果
        if results:
            result_text = "测试结果:\n\n"
            for result in results:
                result_text += f"模型: {result['model_name']}\n"
                result_text += f"测试次数: {result['test_episodes']}\n"
                result_text += f"成功率: {result['success_rate']:.2f}%\n"
                result_text += f"平均步数: {result['avg_steps']:.2f}\n"
                result_text += f"平均奖励: {result['avg_reward']:.2f}\n"
                result_text += f"成功次数: {result['success_count']}/{result['total_tests']}\n\n"
            
            QMessageBox.information(self, "测试结果", result_text)


class MazeWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.agent = QLearningAgent()
        self.timer = QTimer()
        self.timer.timeout.connect(self.train_step)
        self.speed = 10
        self.paused = False
        self.training = False
        self.current_episode_state = None
        self.episode_count = 0
        self.episode_steps = 0
        self.total_reward = 0
        self.episode_rewards = []
        self.target_episodes = 1000
        
        self.agent_pos = list(self.agent.reset_agent())
        
        self.current_view = "d"  # "2d" 或 "3d"
        
        self.initUI()
        
        self.update_display()
        
    def initUI(self):
        self.setWindowTitle("3D迷宫 Q-Learning 训练器")
        self.setGeometry(100, 100, 1400, 900)

        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局 - 使用水平分割器
        main_splitter = QSplitter(Qt.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        view_layout = QHBoxLayout()
        self.view_2d_btn = QPushButton("2D视图")
        self.view_3d_btn = QPushButton("3D视图")
        self.view_2d_btn.clicked.connect(self.switch_to_2d)
        self.view_3d_btn.clicked.connect(self.switch_to_3d)
        view_layout.addWidget(self.view_2d_btn)
        view_layout.addWidget(self.view_3d_btn)
        view_layout.addStretch()
        left_layout.addLayout(view_layout)

        self.maze_3d_widget = Maze3DWidget()
        self.maze_widget = MazeWidget()

        # 默认显示3D视图
        left_layout.addWidget(self.maze_3d_widget)
        left_layout.addWidget(self.maze_widget)
        self.maze_widget.hide()  # 初始隐藏2D视图

        # 层选择器（仅在2D模式下显示）
        self.layer_layout = QHBoxLayout()
        self.layer_label = QLabel("当前层:")
        self.layer_slider = QSlider(Qt.Horizontal)
        self.layer_slider.setMinimum(0)
        self.layer_slider.setMaximum(2)
        self.layer_slider.setValue(0)
        self.layer_slider.valueChanged.connect(self.on_layer_changed)
        self.layer_layout.addWidget(self.layer_label)
        self.layer_layout.addWidget(self.layer_slider)
        left_layout.addLayout(self.layer_layout)

        # 初始隐藏层选择器
        self.layer_label.hide()
        self.layer_slider.hide()

        main_splitter.addWidget(left_panel)

        # 右侧控制区域
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(5, 5, 5, 5)
        right_layout.setSpacing(10)

        # 创建选项卡
        self.tab_widget = QTabWidget()
        self.tab_widget.currentChanged.connect(self.on_tab_changed)

        # 训练控制选项卡
        train_tab = QWidget()
        train_layout = QVBoxLayout(train_tab)
        train_layout.addWidget(self.create_train_group())
        train_layout.addWidget(self.create_param_group())
        self.tab_widget.addTab(train_tab, "训练设置")

        # 奖励设置选项卡
        reward_tab = QWidget()
        reward_layout = QVBoxLayout(reward_tab)
        reward_layout.addWidget(self.create_reward_group())
        self.tab_widget.addTab(reward_tab, "奖励设置")

        # 模型操作选项卡
        model_tab = QWidget()
        model_layout = QVBoxLayout(model_tab)
        model_layout.addWidget(self.create_model_group())
        self.tab_widget.addTab(model_tab, "模型操作")

        map_edit_tab = QWidget()
        map_edit_layout = QVBoxLayout(map_edit_tab)
        map_edit_layout.addWidget(self.create_map_edit_group())
        self.tab_widget.addTab(map_edit_tab, "3D地图编辑")

        # 模型浏览器选项卡
        model_browser_tab = QWidget()   
        model_browser_layout = QVBoxLayout(model_browser_tab)
        self.model_browser = ModelBrowser(self)  # 传递self作为主窗口引用
        model_browser_layout.addWidget(self.model_browser)
        self.tab_widget.addTab(model_browser_tab, "模型浏览器")

        # 添加选项卡到右侧布局
        right_layout.addWidget(self.tab_widget)

        # 奖励图表
        self.reward_plot = ScrollableRewardPlot()
        self.reward_plot.setMinimumHeight(250)
        right_layout.addWidget(self.reward_plot)

        # 状态信息组 - 使用新的状态仪表盘
        self.status_dashboard = StatusDashboard()
        right_layout.addWidget(self.status_dashboard)

        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([700, 700])

        # 设置主布局
        main_layout = QHBoxLayout(central_widget)
        main_layout.addWidget(main_splitter)

        # 切换至3D
        self.switch_to_3d()

        # 初始化状态
        self.update_params()
        self.update_stats()
        self.maze_widget.update_agent(self.agent, self.agent.reset_agent())
    
    def update_status(self):
        """更新状态显示 - 兼容旧方法名"""
        self.update_stats()

    def switch_to_2d(self):
        """切换到2D视图"""
        self.current_view = "2d"
        self.maze_3d_widget.hide()
        self.maze_widget.show()
        self.layer_label.show()
        self.layer_slider.show()
        self.update_display()
        
    def switch_to_3d(self):
        """切换到3D视图"""
        self.current_view = "3d"
        self.maze_widget.hide()
        self.maze_3d_widget.show()
        self.layer_label.hide()
        self.layer_slider.hide()
        self.update_display()
        
    def on_layer_changed(self, layer):
        """当层选择器改变时调用"""
        if self.current_view == "2d":
            self.maze_widget.set_current_layer(layer)
            self.update_display()
    
    def update_display(self):
        """更新显示"""
        if self.current_view == "3d":
            self.maze_3d_widget.update_agent(self.agent, self.agent_pos)
        else:
            self.maze_widget.update_agent(self.agent, self.agent_pos)
            self.maze_widget.update()
    
    def update_params(self):
        """更新学习参数"""
        self.agent.learning_rate = self.lr_spin.value()
        self.agent.discount_factor = self.gamma_spin.value()
        self.agent.epsilon = self.epsilon_spin.value()
    
    def update_speed(self, value):
        """更新训练速度"""
        self.speed = value
        if self.training:
            self.timer.setInterval(1000 // self.speed)
    
    def pause_training(self):
        """暂停训练"""
        if self.training:
            self.paused = not self.paused
            if self.paused:
                self.timer.stop()
                self.pause_button.setText("继续")
            else:
                self.timer.start(1000 // self.speed)
                self.pause_button.setText("暂停")
    
    def stop_training(self):
        """停止训练"""
        self.training = False
        self.paused = False
        self.timer.stop()
        self.start_button.setText("开始训练")
        self.pause_button.setText("暂停")
        
        # 重置训练状态
        self.episode_count = 0
        self.episode_steps = 0
        self.total_reward = 0
        self.episode_rewards = []
        self.progress_bar.setValue(0)
        self.episode_label.setText(f"回合: 0/{self.target_episodes}")
        
        # 重置智能体位置
        self.agent_pos = list(self.agent.reset_agent())
        self.update_display()

    def on_tab_changed(self, index):
        """选项卡切换时的处理函数"""
        if index == 4:  # 模型浏览器选项卡的索引
            self.model_browser.refresh_model_list()
    
    def train_step(self):
        """执行一步训练"""
        if hasattr(self, 'agent') and self.training:
            old_pos = self.agent_pos.copy()
            
            total_reward, terminated = self.agent.run_episode()
            
            if hasattr(self.agent, 'current_pos'):
                # 更新智能体位置到最后一个状态
                self.agent_pos = list(self.agent.current_pos)
            else:
                self.agent_pos = list(self.agent.reset_agent())
            
            # 更新显示
            self.update_display()
            
            # 更新统计信息
            self.episode_count += 1
            self.episode_rewards.append(total_reward)
            
            # 更新统计显示
            self.update_stats()
            
            # 如果达到目标回合数，停止训练
            if self.episode_count >= self.target_episodes:
                self.stop_training()

    def start_training(self):
        """开始训练"""
        if not self.training:
            self.start_time = time.time()
            self.training = True
            self.paused = False
            self.agent.reset_training_stats()
            self.timer.start(1000 // self.speed)
            self.start_button.setText("训练中...")
        
    def update_stats(self):
        """更新统计信息"""
        # 更新进度条
        self.progress_bar.setValue(self.episode_count)
        self.episode_label.setText(f"回合: {self.episode_count}/{self.target_episodes}")
        # 从agent获取统计信息（包括成功率）
        agent_stats = self.agent.get_stats()
        
        # 更新状态仪表盘
        if len(self.episode_rewards) > 0:
            avg_reward = np.mean(self.episode_rewards[-100:])  # 最近100回合的平均奖励
            max_reward = np.max(self.episode_rewards)
            last_reward = self.episode_rewards[-1]
            
            # 计算成功率（到达终点的比例）
            recent_rewards = self.episode_rewards[-100:] if len(self.episode_rewards) >= 100 else self.episode_rewards
            success_count = sum(1 for r in recent_rewards if r > 50)  # 假设奖励>50表示成功
            success_rate = (success_count / len(recent_rewards)) * 100 if recent_rewards else 0
        else:
            avg_reward = 0
            max_reward = 0
            last_reward = 0
            success_rate = 0
        
        stats = {
            'episodes': self.episode_count,
            'epsilon': self.agent.epsilon,
            'last_reward': last_reward,
            'avg_reward': avg_reward,
            'max_reward': max_reward,
            'success_rate': success_rate,
            'current_stage': agent_stats['current_stage'],
            'max_steps': agent_stats['max_steps'],
        }
        
        self.status_dashboard.update_stats(stats)
        
        # 更新奖励图表
        if len(self.episode_rewards) > 0:
            self.reward_plot.update_plot(self.episode_rewards)

    def save_model(self):
        """保存模型"""
        filename, _ = QFileDialog.getSaveFileName(self, "保存模型", "", "JSON Files (*.json)")
        if filename:
            self.agent.save_model(filename)
            QMessageBox.information(self, "提示", "模型已保存")
    
    def load_model(self):
        """加载模型"""
        filename, _ = QFileDialog.getOpenFileName(self, "加载模型", "", "JSON Files (*.json)")
        if filename:
            self.load_model_file(filename)
    
    def load_model_file(self, filename):
        """从文件加载模型"""
        try:
            self.agent.load_model(filename)
            self.maze_widget.update_agent(self.agent, self.agent.reset_agent())
            self.update_status()
            QMessageBox.information(self, "提示", "模型已加载")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"加载模型失败: {str(e)}")
    
    def reset_model(self):
        """重置模型"""
        self.agent = QLearningAgent()
        self.maze_widget.update_agent(self.agent, self.agent.reset_agent())
        self.update_status()
        self.episode_count = 0
        self.episode_steps = 0
        self.total_reward = 0
        self.episode_rewards = []
        self.progress_bar.setValue(0)
        self.episode_label.setText("回合: 0/1000")
        QMessageBox.information(self, "提示", "模型已重置")
    
    def create_train_group(self):
        """创建训练控制组"""
        group = QGroupBox("训练控制")
        layout = QVBoxLayout()
        
        episodes_layout = QHBoxLayout()
        episodes_layout.addWidget(QLabel("训练次数:"))
        self.episodes_spin = QSpinBox()
        self.episodes_spin.setRange(1, 100000)  # 最低1次，最高100000次
        self.episodes_spin.setValue(1000)
        self.episodes_spin.valueChanged.connect(self.update_target_episodes)
        episodes_layout.addWidget(self.episodes_spin)
        
        self.success_hint_label = QLabel("建议训练次数: 根据模型复杂度调整")
        self.success_hint_label.setStyleSheet("color: #666; font-size: 10px;")
        episodes_layout.addWidget(self.success_hint_label)
        layout.addLayout(episodes_layout)
        
        # 训练按钮
        button_layout = QHBoxLayout()
        
        self.start_button = QPushButton("开始训练")
        self.start_button.clicked.connect(self.start_training)
        button_layout.addWidget(self.start_button)
        
        self.pause_button = QPushButton("暂停")
        self.pause_button.clicked.connect(self.pause_training)
        button_layout.addWidget(self.pause_button)
        
        self.stop_button = QPushButton("重置训练")  # 修改按钮文本以明确功能
        self.stop_button.clicked.connect(self.stop_training)
        button_layout.addWidget(self.stop_button)
        
        layout.addLayout(button_layout)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(self.target_episodes)
        layout.addWidget(self.progress_bar)
        
        # 回合标签
        self.episode_label = QLabel("回合: 0/1000")
        layout.addWidget(self.episode_label)
        
        # 速度控制
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("训练速度:"))
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setMinimum(1)
        self.speed_slider.setMaximum(20)
        self.speed_slider.setValue(self.speed)
        self.speed_slider.valueChanged.connect(self.update_speed)
        speed_layout.addWidget(self.speed_slider)
        layout.addLayout(speed_layout)
        
        group.setLayout(layout)
        return group

    def update_target_episodes(self, value):
        """更新目标训练次数"""
        self.target_episodes = value
        self.progress_bar.setMaximum(value)
        self.episode_label.setText(f"回合: {self.episode_count}/{self.target_episodes}")
        
        # 根据训练次数提供建议
        if value < 100:
            hint = "训练次数较少，可能无法充分学习"
            color = "#ff6b6b"
        elif value < 500:
            hint = "适合简单任务的快速训练"
            color = "#ffa500"
        elif value < 2000:
            hint = "适合中等复杂度任务"
            color = "#4ecdc4"
        elif value < 10000:
            hint = "适合复杂任务的深度学习"
            color = "#45b7d1"
        else:
            hint = "超长训练，适合极复杂任务"
            color = "#96ceb4"
        
        self.success_hint_label.setText(f"建议: {hint}")
        self.success_hint_label.setStyleSheet(f"color: {color}; font-size: 10px;")
    
    def create_param_group(self):
        """创建参数设置组"""
        group = QGroupBox("学习参数")
        layout = QGridLayout()
        
        # 学习率
        layout.addWidget(QLabel("学习率:"), 0, 0)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(0.001, 1.0)
        self.lr_spin.setSingleStep(0.01)
        self.lr_spin.setValue(0.1)
        self.lr_spin.valueChanged.connect(self.update_params)
        layout.addWidget(self.lr_spin, 0, 1)
        
        # 折扣因子
        layout.addWidget(QLabel("折扣因子:"), 1, 0)
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.1, 1.0)
        self.gamma_spin.setSingleStep(0.01)
        self.gamma_spin.setValue(0.95)
        self.gamma_spin.valueChanged.connect(self.update_params)
        layout.addWidget(self.gamma_spin, 1, 1)
        
        # 探索率
        layout.addWidget(QLabel("初始探索率:"), 2, 0)
        self.epsilon_spin = QDoubleSpinBox()
        self.epsilon_spin.setRange(0.01, 1.0)
        self.epsilon_spin.setSingleStep(0.01)
        self.epsilon_spin.setValue(1.0)
        self.epsilon_spin.valueChanged.connect(self.update_params)
        layout.addWidget(self.epsilon_spin, 2, 1)
        
        group.setLayout(layout)
        return group
    
    def create_reward_group(self):
        """创建奖励设置组"""
        group = QGroupBox("奖励设置")
        layout = QGridLayout()
        
        # 各种奖励值设置
        layout.addWidget(QLabel("到达终点:"), 0, 0)
        self.goal_reward_spin = QDoubleSpinBox()
        self.goal_reward_spin.setRange(-100, 100)
        self.goal_reward_spin.setValue(100)
        layout.addWidget(self.goal_reward_spin, 0, 1)
        
        layout.addWidget(QLabel("掉入陷阱:"), 1, 0)
        self.trap_reward_spin = QDoubleSpinBox()
        self.trap_reward_spin.setRange(-100, 100)
        self.trap_reward_spin.setValue(-50)
        layout.addWidget(self.trap_reward_spin, 1, 1)
        
        layout.addWidget(QLabel("撞墙:"), 2, 0)
        self.wall_reward_spin = QDoubleSpinBox()
        self.wall_reward_spin.setRange(-100, 100)
        self.wall_reward_spin.setValue(-10)
        layout.addWidget(self.wall_reward_spin, 2, 1)
        
        layout.addWidget(QLabel("每步:"), 3, 0)
        self.step_reward_spin = QDoubleSpinBox()
        self.step_reward_spin.setRange(-10, 10)
        self.step_reward_spin.setValue(-1)
        layout.addWidget(self.step_reward_spin, 3, 1)
        
        group.setLayout(layout)
        return group
    
    def create_model_group(self):
        """创建模型操作组"""
        group = QGroupBox("模型操作")
        layout = QVBoxLayout()
        
        # 保存模型
        self.save_button = QPushButton("保存模型")
        self.save_button.clicked.connect(self.save_model)
        layout.addWidget(self.save_button)
        
        # 加载模型
        self.load_button = QPushButton("加载模型")
        self.load_button.clicked.connect(self.load_model)
        layout.addWidget(self.load_button)
        
        # 重置模型
        self.reset_button = QPushButton("重置模型")
        self.reset_button.clicked.connect(self.reset_model)
        layout.addWidget(self.reset_button)
        
        group.setLayout(layout)
        return group
    
    def create_map_edit_group(self):
        group = QGroupBox("3D地图编辑器")
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        layout = QVBoxLayout()
        
        # 地图大小设置
        size_layout = QGridLayout()
        size_layout.addWidget(QLabel("深度:"), 0, 0)
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(2, 5)
        self.depth_spin.setValue(3)
        self.depth_spin.valueChanged.connect(self.resize_maze)
        size_layout.addWidget(self.depth_spin, 0, 1)
        
        size_layout.addWidget(QLabel("高度:"), 1, 0)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(3, 10)
        self.height_spin.setValue(4)
        self.height_spin.valueChanged.connect(self.resize_maze)
        size_layout.addWidget(self.height_spin, 1, 1)
        
        size_layout.addWidget(QLabel("宽度:"), 2, 0)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(3, 10)
        self.width_spin.setValue(4)
        self.width_spin.valueChanged.connect(self.resize_maze)
        size_layout.addWidget(self.width_spin, 2, 1)
        
        # 层选择控件
        size_layout.addWidget(QLabel("编辑层:"), 3, 0)
        self.edit_layer_slider = QSlider(Qt.Horizontal)
        self.edit_layer_slider.setMinimum(0)
        self.edit_layer_slider.setMaximum(self.depth_spin.value() - 1)
        self.edit_layer_slider.setValue(0)
        self.edit_layer_slider.valueChanged.connect(self.change_edit_layer)
        size_layout.addWidget(self.edit_layer_slider, 3, 1)
        
        layout.addLayout(size_layout)
        
        # 可编辑的地图部件
        self.editable_maze = EditableMazeWidget()
        layout.addWidget(self.editable_maze)
        
        # 应用按钮
        self.apply_map_button = QPushButton("应用地图")
        self.apply_map_button.clicked.connect(self.apply_custom_map)
        layout.addWidget(self.apply_map_button)
        
        group.setLayout(layout)
        return group
    
    def change_edit_layer(self, layer):
        """切换地图编辑器的当前层"""
        self.editable_maze.set_current_layer(layer)
    
    def resize_maze(self):
        depth = self.depth_spin.value()
        height = self.height_spin.value()
        width = self.width_spin.value()
        
        # 更新层选择滑块的最大值
        self.edit_layer_slider.setMaximum(depth - 1)
        
        self.editable_maze.resize_maze(depth, height, width)
    
    def apply_custom_map(self):
        # 创建新的agent
        self.agent = QLearningAgent()
        
        # 设置自定义地图
        self.agent.maze_depth = self.editable_maze.maze_depth
        self.agent.maze_height = self.editable_maze.maze_height
        self.agent.maze_width = self.editable_maze.maze_width
        self.agent.maze_layout = self.editable_maze.maze_layout.copy()
        
        # 重新初始化Q表
        self.agent.q_table = np.random.uniform(-0.01, 0.01, 
                                              (self.agent.maze_depth, 
                                               self.agent.maze_height, 
                                               self.agent.maze_width, 6))
        
        # 重置训练状态
        self.agent.episodes = 0
        self.agent.total_rewards = []
        self.agent.visit_counts = np.zeros((self.agent.maze_depth, self.agent.maze_height, self.agent.maze_width))
        
        self.agent_pos = list(self.agent.reset_agent())
        
        # 更新层选择控件
        self.layer_slider.setMaximum(self.agent.maze_depth - 1)
        
        # 更新界面
        self.maze_widget.update_agent(self.agent, self.agent_pos)
        self.update_stats()
        self.progress_bar.setValue(0)
        self.episode_label.setText("回合: 0/1000")
        
        QMessageBox.information(self, "提示", "自定义3D地图已应用，训练已重置")

def main(): 
    app = QApplication(sys.argv)
    window = MazeWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
