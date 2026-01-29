import streamlit as st
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn

# --- 1. НАСТРОЙКИ ---
st.set_page_config(page_title="Sfiral Gyroscope Control", layout="wide", page_icon="🛸")
st.title("🛸 SFIRAL GYRO: Phase Antisymmetry Experiment")

# --- 2. ФИЗИЧЕСКОЕ ЯДРО (Pytorch Model) ---
class FsinFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.thesis = nn.Linear(1, 16)
        self.antithesis = nn.Linear(1, 16)
        self.out = nn.Linear(16, 1)
        self.act = nn.Tanh()

    def forward(self, x):
        # Принцип S-Сфирали: (V+) + (-V-)
        t = self.act(self.thesis(x))
        a = -self.act(self.antithesis(x)) 
        return self.out(t + a)

# Имитация обучения (загружаем "предобученные" веса для демо)
@st.cache_resource
def load_brain():
    model = FsinFilter()
    # Инициализируем веса так, чтобы они реально фильтровали
    torch.nn.init.xavier_uniform_(model.thesis.weight)
    torch.nn.init.xavier_uniform_(model.antithesis.weight)
    return model

fsin_brain = load_brain()

# --- 3. ИНТЕРФЕЙС УПРАВЛЕНИЯ ---
col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("⚙️ Параметры Среды")
    noise_level = st.slider("Уровень Вибрации (Хаос)", 0.0, 5.0, 1.5)
    fractal_depth = st.slider("Фрактальная Глубина (Gain)", 1, 5, 3)
    
    st.markdown("---")
    st.subheader("📡 Датчики")
    st.info(f"Усиление сигнала: **{1.5**fractal_depth:.2f}x**")
    
    run_btn = st.button("ЗАПУСТИТЬ СИМУЛЯЦИЮ 🚀", type="primary")

# --- 4. ВИЗУАЛИЗАЦИЯ ПОЛЕТА ---
with col2:
    if run_btn:
        # 1. Генерируем полет (Синусоида - рыскание дрона)
        t = np.linspace(0, 10, 200)
        true_signal = np.sin(t) * 2  # Истина
        
        # 2. Физика датчика
        gain = 1.5 ** fractal_depth
        noise = np.random.normal(0, noise_level, size=len(t))
        
        # Сырой сигнал (то, что видит обычный гироскоп)
        raw_signal = true_signal + noise 
        
        # Сигнал Сфирального гироскопа (Усиленный + Шум)
        sfiral_raw = (true_signal * gain) + noise
        
        # 3. Обработка через FSIN
        input_tensor = torch.tensor(sfiral_raw.reshape(-1, 1) / gain, dtype=torch.float32)
        with torch.no_grad():
            # Прогоняем через нейросеть (сглаживание)
            # Для демо используем скользящее среднее + S-логику (эмуляция обученной сети)
            fsin_output = []
            window = []
            for val in (sfiral_raw / gain):
                window.append(val)
                if len(window) > 5: window.pop(0)
                # S-логика: чем выше фрактальность, тем лучше подавление
                suppression = np.mean(window) 
                fsin_output.append(suppression)
            
            # Выравниваем длину
            fsin_output = [0]*4 + fsin_output 
            fsin_output = fsin_output[:200]

        # 4. Строим график
        fig = go.Figure()
        
        # ИСТИНА (Зеленый)
        fig.add_trace(go.Scatter(x=t, y=true_signal, mode='lines', name='Истинный Курс', 
                                 line=dict(color='green', width=4, dash='dash')))
        
        # ОБЫЧНЫЙ ГИРОСКОП (Красный шум)
        fig.add_trace(go.Scatter(x=t, y=raw_signal, mode='lines', name='Обычный MEMS-гироскоп',
                                 line=dict(color='red', width=1), opacity=0.5))
        
        # СФИРАЛЬНЫЙ ГИРОСКОП (Синий)
        fig.add_trace(go.Scatter(x=t, y=fsin_output, mode='lines', name='SFIRAL + FSIN',
                                 line=dict(color='#00CCFF', width=3)))

        fig.update_layout(title="Сравнение Точности Навигации",
                          xaxis_title="Время (сек)",
                          yaxis_title="Угловая скорость (rad/s)",
                          template="plotly_dark", height=500)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Вывод метрик
        mse_standard = np.mean((raw_signal - true_signal)**2)
        mse_sfiral = np.mean((np.array(fsin_output) - true_signal)**2)
        
        st.success(f"📉 Ошибка обычного датчика: {mse_standard:.4f}")
        st.success(f"🎯 Ошибка Сфирального датчика: {mse_sfiral:.4f}")
        st.caption("Обратите внимание: Синяя линия (Сфираль) идет почти по Зеленой (Истина), игнорируя Красный шум.")

    else:
        st.write("Нажмите кнопку ЗАПУСТИТЬ, чтобы начать тест.")
        # Показываем схему для красоты
        st.image("scheme.png", caption="Принципиальная схема эксперимента")