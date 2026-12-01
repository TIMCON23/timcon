import numpy as np
import matplotlib.pyplot as plt

# Параметри моделі
n = np.arange(1, 151, 1)    # Кількість датчиків від 1 до 150
p_err = 0.015               # Базова ймовірність помилки оператора (1.5%)
ka = 0.82                   # Коефіцієнт автоматизації ML (82%)

# Математичні формули
# 1. Без автоматизації
p_system_manual = 1 - (1 - p_err)**n

# 2. З ML-фільтрацією (зменшення ефективної кількості подій для людини)
n_effective = n * (1 - ka)
p_system_ml = 1 - (1 - p_err)**n_effective

# Створення графіка
plt.figure(figsize=(12, 7))
plt.style.use('seaborn-v0_8-muted') # Стильний вигляд

# Малюємо лінії
plt.plot(n, p_system_manual, 'r-', label=f'Ручний моніторинг ($P_{{err}}={p_err}$)', linewidth=2.5)
plt.plot(n, p_system_ml, 'g-', label=f'З ML-фільтрацією ($K_a={ka*100}\%$)', linewidth=2.5)

# Додаємо анотацію для критичної точки
plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
plt.text(1, 0.52, 'Поріг ризику 50%', color='gray', fontsize=10)

# Оформлення
plt.title('Вплив ML-автоматизації на надійність системи', fontsize=14, fontweight='bold')
plt.xlabel('Кількість датчиків у системі ($n$)', fontsize=12)
plt.ylabel('Ймовірність помилки системи ($P_{system}$)', fontsize=12)
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.legend(loc='lower right', fontsize=11)
plt.ylim(0, 1.05)
plt.xlim(0, 150)

# Додаємо пояснювальний текст на графік
plt.annotate('Експоненціальне зростання\nкогнітивного навантаження', 
             xy=(40, 0.45), xytext=(10, 0.7),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1))

plt.tight_layout()
plt.show()
