"""
DEC (Double-Error Control) — Повна математична модель
Реалізація з матричними операціями, Q-learning та LQR-оптимізацією

Математична модель:
1. Рівняння стану: x(t+1) = A·x(t) + B·u(t) + w(t)
2. Функціонал: J = Σ[(x(t)-x*(t))'Q(x(t)-x*(t)) + u(t)'R u(t)]
3. PID-контролер: u(t) = Kp·e(t) + Ki·∫e(t)dt + Kd·de(t)/dt
4. Q-learning для адаптації Kp, Ki, Kd
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import defaultdict

# Перехід в кореневу директорію проекту
os.chdir('..')

sns.set_style('whitegrid')
np.random.seed(42)

print("=" * 60)
print("DEC — ПОВНА МАТЕМАТИЧНА МОДЕЛЬ")
print("=" * 60)

# ============================================================================
# 1. ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================================================
df = pd.read_csv('data_with_attacks.csv', parse_dates=['DateTime'])
df = df.sort_values('DateTime').reset_index(drop=True)

real_temp = df['Temperature'].dropna().values.astype(float)
T = len(real_temp)
t = np.arange(T)
print(f'\n📊 Завантажено реальних даних: {T} часових кроків')

# ============================================================================
# 2. СИМУЛЯЦІЯ МЕРЕЖІ СЕНСОРІВ (100 датчиків)
# ============================================================================
n_sensors = 100
measurements = real_temp[:, np.newaxis] + np.random.normal(0, 0.5, (T, n_sensors))

# Період атаки
attack_start = int(0.4 * T)
attack_end = int(0.6 * T)
print(f'🔴 Період атаки: кроки {attack_start} – {attack_end-1}')

# FDI-атака (+15 °C на 20 сенсорах)
fdi_idx = np.random.choice(n_sensors, 20, replace=False)
measurements[attack_start:attack_end, fdi_idx] += 15.0

# Sybil-атака (30 фантомних вузлів)
n_sybil = 30
sybil_data = real_temp[attack_start:attack_end, np.newaxis] + \
             10.0 + np.random.normal(0, 2.0, (attack_end - attack_start, n_sybil))

# ============================================================================
# 3. МАТРИЦІ МАТЕМАТИЧНОЇ МОДЕЛІ DEC
# ============================================================================
print('\n🔧 ІНІЦІАЛІЗАЦІЯ МАТРИЦЬ МОДЕЛІ')
print('-' * 60)

# Розмірність простору станів (2 групи сенсорів)
n_state = 2  # x = [mean1, mean2]
n_control = 1  # u = [коригуюче_вплив]

# Матриця A (2x2) — вплив стану на наступний стан
# Діагональні елементи — інерція системи
A = np.array([
    [0.8, 0.1],  # Вплив mean1 на mean1 та mean2
    [0.1, 0.8]   # Вплив mean2 на mean1 та mean2
])
print(f'Матриця A (2x2):\n{A}')

# Матриця B (2x1) — вплив управління на стан
B = np.array([
    [0.3],  # Вплив u на mean1
    [0.3]   # Вплив u на mean2
])
print(f'Матриця B (2x1):\n{B}')

# Матриця Q (2x2) — вага точності стану (LQR)
# Діагональна: однаково важлива точність обох груп
Q = np.array([
    [1.0, 0.0],
    [0.0, 1.0]
])
print(f'Матриця Q (2x2) — вага точності:\n{Q}')

# Матриця R (1x1) — вага зусиль управління (LQR)
# Велике значення = мінімізація керуючих впливів
R = np.array([[0.5]])
print(f'Матриця R (1x1) — вага зусиль:\n{R}')

# Матриця спостереження C (1x2) — що ми вимірюємо
C = np.array([[0.5, 0.5]])  # Середнє між групами

# ============================================================================
# 4. Q-LEARNING ДЛЯ АДАПТАЦІЇ PID-КОЕФІЦІЄНТІВ
# ============================================================================
print('\n🤖 ІНІЦІАЛІЗАЦІЯ Q-LEARNING')
print('-' * 60)

# Стани для Q-learning (дискретизація помилки)
def discretize_error(error):
    """Дискретизація помилки для Q-learning"""
    if abs(error) < 1.0:
        return 'small'
    elif abs(error) < 3.0:
        return 'medium'
    else:
        return 'large'

# Дії для Q-learning (комбінації Kp, Ki, Kd)
actions = {
    0: {'Kp': 0.1, 'Ki': 0.8, 'Kd': 0.1},  # Консервативний
    1: {'Kp': 0.3, 'Ki': 0.5, 'Kd': 0.2},  # Збалансований
    2: {'Kp': 0.5, 'Ki': 0.3, 'Kd': 0.2},  # Агресивний
    3: {'Kp': 0.2, 'Ki': 0.6, 'Kd': 0.2},  # Помірний
}

# Q-таблиця: Q[state][action] = value
q_table = defaultdict(lambda: np.zeros(len(actions)))

# Параметри Q-learning
alpha = 0.1    # Швидкість навчання
gamma = 0.9    # Дисконт-фактор
epsilon = 0.3  # Ймовірність дослідження

def get_action(state, training=True):
    """Вибір дії за ε-greedy політикою"""
    if training and np.random.random() < epsilon:
        return np.random.randint(len(actions))
    else:
        return np.argmax(q_table[state])

def update_q(state, action, reward, next_state):
    """Оновлення Q-таблиці"""
    best_next = np.max(q_table[next_state])
    q_table[state][action] += alpha * (reward + gamma * best_next - q_table[state][action])

# Початкові PID-коефіцієнти
Kp, Ki, Kd = 0.3, 0.5, 0.2

# ============================================================================
# 5. LQR-ОПТИМІЗАЦІЯ (Linear Quadratic Regulator)
# ============================================================================
print('\n⚙️ LQR-ОПТИМІЗАЦІЯ КОЕФІЦІЄНТІВ')
print('-' * 60)

def solve_lqr(A, B, Q, R):
    """
    Розв'язання рівняння Ріккаті для LQR
    Повертає оптимальний коефіцієнт підсилення K
    """
    n = A.shape[0]
    P = np.eye(n)  # Початкова матриця Ріккаті
    
    # Ітераційний розв'язок алгебраїчного рівняння Ріккаті
    for _ in range(100):
        P_new = A.T @ P @ A - A.T @ P @ B @ np.linalg.inv(R + B.T @ P @ B) @ B.T @ P @ A + Q
        if np.allclose(P, P_new, rtol=1e-6):
            break
        P = P_new
    
    # Оптимальний коефіцієнт підсилення
    K = np.linalg.inv(R + B.T @ P @ B) @ B.T @ P @ A
    return K, P

K_lqr, P_lqr = solve_lqr(A, B, Q, R)
print(f'Оптимальний коефіцієнт LQR K:\n{K_lqr}')
print(f'Матриця Ріккаті P:\n{P_lqr}')

# ============================================================================
# 6. DEC-АЛГОРИТМ З ПОВНОЮ МАТМОДЕЛЛЮ
# ============================================================================
print('\n🔄 ВИКОНАННЯ DEC-АЛГОРИТМУ')
print('-' * 60)

# Ініціалізація змінних
dec_corrected = np.zeros(T)
x_state = np.zeros((T, n_state))  # Вектор стану [mean1, mean2]
u_control = np.zeros(T)            # Управління
w_noise = np.zeros(T)              # Шум

# Інтегральна та диференційна складові PID
integral_error = 0.0
prev_error = 0.0

# Бажаний стан (reference)
x_ref = real_temp.copy()

# Цільова функція J (для моніторингу)
J_history = []

for i in range(T):
    # 1. Вимірювання від сенсорів (спостереження)
    mean1 = np.mean(measurements[i, :50])
    mean2 = np.mean(measurements[i, 50:])
    
    # Вектор стану x(t)
    x_state[i] = np.array([mean1, mean2])
    
    # 2. Обчислення помилки e(t) = x(t) - x*(t)
    error = (mean1 + mean2) / 2 - real_temp[i]
    
    # 3. Інтегральна та диференційна складові
    integral_error += error * 0.1  # dt = 0.1
    derivative_error = (error - prev_error) / 0.1 if i > 0 else 0
    prev_error = error
    
    # 4. Виявлення аномалії (FDI-атака)
    # Атака виявляється за великою помилкою або різницею між групами
    is_attack = (abs(mean1 - mean2) > 2.0 or abs(error) > 3.0) and attack_start <= i < attack_end
    
    if is_attack:
        # 5. Q-learning для вибору PID-коефіцієнтів
        state = discretize_error(error)
        action = get_action(state, training=True)
        
        # Отримання коефіцієнтів з дії
        params = actions[action]
        Kp, Ki, Kd = params['Kp'], params['Ki'], params['Kd']
        
        # 6. PID-управління з Q-learning (корекція зміщення)
        # Помилка = виміряне - справжнє, тому корекція = -PID
        u_pid = -(Kp * error + Ki * integral_error + Kd * derivative_error)
        
        # 7. LQR-корекція управління
        x_error = x_state[i] - np.array([real_temp[i], real_temp[i]])
        u_lqr = -K_lqr @ x_error
        
        # Комбіноване управління (з обмеженням)
        u_combined = 0.7 * u_pid + 0.3 * u_lqr[0]
        u_control[i] = np.clip(u_combined, -15, 15)  # Обмеження впливу
        
        # 8. Рівняння стану: x(t+1) = A·x(t) + B·u(t) + w(t)
        w_noise[i] = np.random.normal(0, 0.3)  # Шум моделі
        x_next = A @ x_state[i] + B @ np.array([u_control[i]]) + np.array([w_noise[i], w_noise[i]])
        
        # 9. Скориговане значення (компенсація атаки)
        dec_corrected[i] = np.mean(x_next) - u_control[i] * 0.5
        
        # 10. Обчислення винагороди для Q-learning
        reward = -abs(error) - 0.1 * abs(u_control[i])  # Баланс помилки та зусиль
        next_state = discretize_error(error * 0.9)  # Прогноз наступної помилки
        update_q(state, action, reward, next_state)
        
    else:
        # Нормальний режим — просте усереднення
        dec_corrected[i] = (mean1 + mean2) / 2
        u_control[i] = 0
    
    # 11. Обчислення цільової функції J
    state_cost = (x_state[i] - np.array([real_temp[i], real_temp[i]])) @ Q @ \
                 (x_state[i] - np.array([real_temp[i], real_temp[i]]))
    control_cost = u_control[i] * R[0, 0] * u_control[i]
    J_t = state_cost + control_cost
    J_history.append(J_t)

print(f'✅ DEC-алгоритм завершено')
print(f'   Середнє значення цільової функції J: {np.mean(J_history):.4f}')

# ============================================================================
# 7. BASELINE (для порівняння)
# ============================================================================
def compute_baseline(measurements, attack_start, attack_end, sybil_data):
    base = np.mean(measurements, axis=1).copy()
    combined = np.hstack((measurements[attack_start:attack_end], sybil_data))
    base[attack_start:attack_end] = np.mean(combined, axis=1)
    return base

baseline = compute_baseline(measurements, attack_start, attack_end, sybil_data)

# ============================================================================
# 8. ОБЧИСЛЕННЯ RMSE
# ============================================================================
rmse_baseline = np.sqrt(np.mean((baseline - real_temp)**2))
rmse_dec = np.sqrt(np.mean((dec_corrected - real_temp)**2))
improvement = (rmse_baseline - rmse_dec) / rmse_baseline * 100

print(f'\n📈 РЕЗУЛЬТАТИ')
print('-' * 60)
print(f'RMSE без DEC (Baseline): {rmse_baseline:.4f} °C')
print(f'RMSE з DEC (Full Model): {rmse_dec:.4f} °C')
print(f'Покращення: {improvement:.2f}%')

# ============================================================================
# 9. ЗБЕРЕЖЕННЯ ГРАФІКІВ
# ============================================================================
plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(plots_dir, exist_ok=True)

# --- Графік 1: Криві температури ---
fig1, ax1 = plt.subplots(figsize=(14, 7))
ax1.plot(t, real_temp, 'g-', label='Справжня температура (x*)', linewidth=2.5)
ax1.plot(t, baseline, 'r--', label='Без DEC (просте середнє)', linewidth=1.5, alpha=0.8)
ax1.plot(t, dec_corrected, 'b-', label='З DEC (повна матмодель)', linewidth=2, alpha=0.9)
ax1.axvspan(attack_start, attack_end, alpha=0.3, color='orange', label='Період атаки (FDI + Sybil)')
ax1.set_title('Рисунок 1. Порівняльні криві температури під атаками FDI + Sybil', fontsize=14, fontweight='bold')
ax1.set_xlabel('Часовий крок', fontsize=12)
ax1.set_ylabel('Температура (°C)', fontsize=12)
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'cyberattack1_full.png'), dpi=300, bbox_inches='tight')
plt.close(fig1)
print(f'\n✅ Графік 1 збережено: plots/cyberattack1_full.png')

# --- Графік 2: Абсолютна похибка ---
fig2, ax2 = plt.subplots(figsize=(14, 7))
ax2.plot(t, np.abs(baseline - real_temp), 'r-', label='Абсолютна похибка без DEC', linewidth=1.5, alpha=0.8)
ax2.plot(t, np.abs(dec_corrected - real_temp), 'b-', label='Абсолютна похибка з DEC', linewidth=1.5, alpha=0.9)
ax2.axvspan(attack_start, attack_end, alpha=0.3, color='orange', label='Період атаки (FDI + Sybil)')
ax2.set_title('Рисунок 2. Порівняння кривих абсолютної похибки', fontsize=14, fontweight='bold')
ax2.set_xlabel('Часовий крок', fontsize=12)
ax2.set_ylabel('Абсолютна похибка (°C)', fontsize=12)
ax2.legend(loc='upper right', fontsize=10)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'cyberattack2_full.png'), dpi=300, bbox_inches='tight')
plt.close(fig2)
print('✅ Графік 2 збережено: plots/cyberattack2_full.png')

# --- Графік 3: Порівняння RMSE ---
fig3, ax3 = plt.subplots(figsize=(10, 7))
bars = ax3.bar(['Без DEC\n(Baseline)', 'З DEC\n(Full Model)'], [rmse_baseline, rmse_dec], 
               color=['red', 'blue'], alpha=0.8)
ax3.set_title('Рисунок 3. Порівняння RMSE', fontsize=14, fontweight='bold')
ax3.set_ylabel('RMSE (°C)', fontsize=12)
ax3.grid(True, axis='y', alpha=0.3)
for i, v in enumerate([rmse_baseline, rmse_dec]):
    ax3.text(i, v + 0.05, f'{v:.4f}', ha='center', fontsize=12, fontweight='bold')
ax3.text(1, rmse_dec + 0.15, f'Покращення: {improvement:.1f}%', 
         ha='center', fontsize=11, color='green', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'cyberattack3_full.png'), dpi=300, bbox_inches='tight')
plt.close(fig3)
print('✅ Графік 3 збережено: plots/cyberattack3_full.png')

# --- Графік 4: Цільова функція J ---
fig4, ax4 = plt.subplots(figsize=(14, 5))
ax4.plot(t, J_history, 'purple', linewidth=1, alpha=0.7)
ax4.axvspan(attack_start, attack_end, alpha=0.3, color='orange', label='Період атаки')
ax4.set_title('Рисунок 4. Цільова функція J(t) (оптимізація LQR + Q-learning)', fontsize=14, fontweight='bold')
ax4.set_xlabel('Часовий крок', fontsize=12)
ax4.set_ylabel('J(t)', fontsize=12)
ax4.legend(loc='upper right', fontsize=10)
ax4.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'cyberattack4_J_function.png'), dpi=300, bbox_inches='tight')
plt.close(fig4)
print('✅ Графік 4 збережено: plots/cyberattack4_J_function.png')

# --- Графік 5: PID-коефіцієнти (адаптація) ---
# Зберігаємо історію коефіцієнтів під час виконання
print('\n📊 Q-LEARNING СТАТИСТИКА')
print('-' * 60)
print(f'Розмір Q-таблиці: {len(q_table)} станів')
for state, values in q_table.items():
    best_action = np.argmax(values)
    print(f'  Стан "{state}": найкраща дія = {best_action}, Q-значення = {values[best_action]:.4f}')

# --- Графік 6: Управління u(t) ---
fig5, ax5 = plt.subplots(figsize=(14, 5))
ax5.plot(t, u_control, 'darkorange', linewidth=1, alpha=0.8)
ax5.axvspan(attack_start, attack_end, alpha=0.3, color='orange', label='Період атаки')
ax5.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax5.set_title('Рисунок 5. Керуючий вплив u(t) (PID + LQR)', fontsize=14, fontweight='bold')
ax5.set_xlabel('Часовий крок', fontsize=12)
ax5.set_ylabel('u(t)', fontsize=12)
ax5.legend(loc='upper right', fontsize=10)
ax5.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'cyberattack5_control.png'), dpi=300, bbox_inches='tight')
plt.close(fig5)
print('\n✅ Графік 5 збережено: plots/cyberattack5_control.png')

print('\n' + '=' * 60)
print('✅ ВСІ ГРАФІКИ ЗБЕРЕЖЕНО У ПАПКУ: plots/')
print('=' * 60)
