import streamlit as st
import numpy as np
import plotly.graph_objects as go

# --- 1. НАСТРОЙКИ ---
st.set_page_config(page_title="Sfiral: Latency Battle", layout="wide", page_icon="⚔️")
st.title("⚔️ SFIRAL VS STANDARD FILTER: The Latency War")

# --- 2. ФИЗИКА ---
class Drone:
    def __init__(self, color):
        self.angle = 0.0
        self.velocity = 0.0
        self.history = []

    def physics_step(self, force, wind):
        # Инерция
        self.velocity += (force + wind) * 0.2
        self.velocity *= 0.9 # Сопротивление воздуха
        self.angle += self.velocity
        self.history.append(self.angle)

def pid(target, current, kp=0.2, kd=3.0):
    error = target - current
    return error * kp # Упрощенный PID для наглядности сноса

# --- 3. ИНТЕРФЕЙС ---
col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("⚙️ Условия")
    wind_speed = st.slider("Скорость Ветра (Снос)", 0.0, 5.0, 3.0)
    noise_lvl = st.slider("Шум Датчиков", 0.0, 20.0, 10.0)
    
    st.info("ℹ️ Теперь оба дрона имеют защиту от шума. Но Красный использует обычный фильтр (инерцию), а Синий — адаптивный.")
    
    if st.button("🚀 НАЧАТЬ ЧЕСТНЫЙ ТЕСТ", type="primary"):
        run = True
    else:
        run = False

# --- 4. ЯДРО ---
if run:
    red = Drone("red")
    blue = Drone("blue")
    
    # ПАМЯТЬ ФИЛЬТРОВ
    red_filter_val = 0.0
    blue_filter_val = 0.0
    
    steps = 400
    
    for t in range(steps):
        # 1. СРЕДА
        # Ветер меняет направление каждые 50 тиков (резкие порывы)
        wind = np.sin(t * 0.05) * wind_speed
        noise = np.random.normal(0, noise_lvl)
        
        # === КРАСНЫЙ (STANDARD FILTER) ===
        red_raw = red.angle + noise
        
        # ОБЫЧНЫЙ ФИЛЬТР (Exponential Moving Average)
        # Мы вынуждены ставить сильный коэффициент (0.05), чтобы убить шум
        # Это создает ЛАГ (Задержку)
        red_filter_val = (red_filter_val * 0.95) + (red_raw * 0.05)
        
        # Автопилот управляет по запоздалым данным
        red_force = pid(0, red_filter_val)
        red.physics_step(red_force, wind)
        
        # === СИНИЙ (SFIRAL ADAPTIVE) ===
        blue_raw = blue.angle + noise
        
        # АДАПТИВНЫЙ ФИЛЬТР
        # Считаем "Дельту" (насколько данные изменились)
        delta = abs(blue_raw - blue_filter_val)
        
        # Если изменение огромное (> шум) -> значит это ветер! Реагируем мгновенно!
        if delta > (noise_lvl * 0.5):
            alpha = 0.8 # Быстрая реакция
        else:
            alpha = 0.05 # Жесткая фильтрация (тишина)
            
        blue_filter_val = (blue_filter_val * (1 - alpha)) + (blue_raw * alpha)
        
        blue_force = pid(0, blue_filter_val)
        blue.physics_step(blue_force, wind)

    # --- 5. ВИЗУАЛИЗАЦИЯ ---
    with col2:
        st.subheader("📊 Реакция на Ветер")
        
        fig = go.Figure()
        
        # Ветер (подсказка)
        fig.add_trace(go.Scatter(y=np.sin(np.arange(steps)*0.05)*10, name='Сила Ветра',
                                 line=dict(color='gray', width=1, dash='dot'), opacity=0.3))
        
        # Красный
        fig.add_trace(go.Scatter(y=red.history, name='Standard Filter (Lags)',
                                 line=dict(color='#FF4B4B', width=3)))
        
        # Синий
        fig.add_trace(go.Scatter(y=blue.history, name='Sfiral Adaptive (Real-time)',
                                 line=dict(color='#00CCFF', width=4)))
        
        fig.update_layout(title="Отклонение от курса (Меньше = Лучше)", template="plotly_dark", height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Считаем "Ошибку удержания курса" (отклонение от 0)
        err_red = np.sum(np.abs(red.history))
        err_blue = np.sum(np.abs(blue.history))
        
        c1, c2 = st.columns(2)
        c1.error(f"🔴 Ошибка курса (Drift): {int(err_red)}")
        c2.success(f"🔵 Ошибка курса (Drift): {int(err_blue)}")
        
        if err_red > err_blue:
            st.success(f"🏆 Синий дрон среагировал быстрее и отклонился в {err_red/err_blue:.1f} раз меньше!")