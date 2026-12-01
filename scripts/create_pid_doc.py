"""
Створення документа pid.docx з детальним описом підбору PID-коефіцієнтів у методі DEC
"""

from docx import Document
from docx.shared import Pt, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn

# Створення документа
doc = Document()

# Налаштування стилю
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)

# ============================================================================
# ЗАГОЛОВОК
# ============================================================================
title = doc.add_heading('МЕТОД ПІДБОРУ PID-КОЕФІЦІЄНТІВ У МЕТОДІ DEC', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()
doc.add_paragraph('Double-Error Control (DEC) — Подвійний контроль з адаптивним PID-регулюванням')
doc.add_paragraph()

# ============================================================================
# ЗМІСТ
# ============================================================================
doc.add_heading('ЗМІСТ', level=1)

toc = [
    '1. ВСТУП',
    '2. МАТЕМАТИЧНА МОДЕЛЬ DEC',
    '3. PID-РЕГУЛЮВАННЯ У МЕТОДІ DEC',
    '4. Q-LEARNING ДЛЯ АДАПТАЦІЇ PID-КОЕФІЦІЄНТІВ',
    '5. ДИСКРЕТИЗАЦІЯ СТАНУ СИСТЕМИ',
    '6. ТАБЛИЦЯ ДІЙ (PID-СТРАТЕГІЇ)',
    '7. АЛГОРИТМ ВИБОРУ КОЕФІЦІЄНТІВ',
    '8. ФОРМУЛА ОНОВЛЕННЯ Q-ТАБЛИЦІ',
    '9. ФОРМУЛА ВИНАГОРОДИ (REWARD)',
    '10. ПРИКЛАД РОБОТИ АЛГОРИТМУ',
    '11. РЕЗУЛЬТАТИ НАВЧАННЯ',
    '12. ПОРІВНЯННЯ ПІДХОДІВ',
    '13. ВИСНОВКИ',
]

for item in toc:
    doc.add_paragraph(item, style='List Number')

doc.add_page_break()

# ============================================================================
# 1. ВСТУП
# ============================================================================
doc.add_heading('1. ВСТУП', level=1)

p = doc.add_paragraph()
p.add_run('Метод DEC (Double-Error Control)')
p.add_run(' — це метод захисту систем моніторингу від кібератак типів ')
run1 = p.add_run('FDI (False Data Injection)')
run1.italic = True
p.add_run(' та ')
run2 = p.add_run('Sybil')
run2.italic = True
p.add_run('. Основна ідея полягає у використанні подвійного контролю сенсорів з адаптивним PID-регулюванням.')

doc.add_paragraph()
doc.add_paragraph(
    'Ключова особливість методу — автоматичний підбір коефіцієнтів PID-регулятора '
    'за допомогою алгоритму Q-learning (навчання з підкріпленням). Це дозволяє системі '
    'адаптуватися до різних умов роботи без участі людини.'
)

# ============================================================================
# 2. МАТЕМАТИЧНА МОДЕЛЬ DEC
# ============================================================================
doc.add_heading('2. МАТЕМАТИЧНА МОДЕЛЬ DEC', level=1)

doc.add_paragraph('Математична модель DEC включає:')

table = doc.add_table(rows=1, cols=2)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Компонент'
hdr_cells[1].text = 'Опис'

rows_data = [
    ('Рівняння стану', 'x(t+1) = A·x(t) + B·u(t) + w(t)'),
    ('Функціонал оптимізації', 'J = Σ[(x(t)-x*(t))\'Q(x(t)-x*(t)) + u(t)\'R u(t)]'),
    ('PID-регулятор', 'u(t) = Kp·e(t) + Ki·∫e(t)dt + Kd·de(t)/dt'),
    ('Q-learning', 'Адаптація Kp, Ki, Kd у реальному часі'),
]

for component, desc in rows_data:
    row_cells = table.add_row().cells
    row_cells[0].text = component
    row_cells[1].text = desc

doc.add_paragraph()
doc.add_paragraph('де:')
doc.add_paragraph('x(t) — вектор стану (поточні дані від сенсорів)', style='List Bullet')
doc.add_paragraph('u(t) — вектор управління (коригуючі дії)', style='List Bullet')
doc.add_paragraph('A, B — матриці коефіцієнтів впливу', style='List Bullet')
doc.add_paragraph('w(t) — вектор шуму (невизначеність, атаки)', style='List Bullet')
doc.add_paragraph('x*(t) — бажаний стан (оптимальні значення)', style='List Bullet')
doc.add_paragraph('Q, R — вагові матриці оптимізації', style='List Bullet')

doc.add_page_break()

# ============================================================================
# 3. PID-РЕГУЛЮВАННЯ У МЕТОДІ DEC
# ============================================================================
doc.add_heading('3. PID-РЕГУЛЮВАННЯ У МЕТОДІ DEC', level=1)

doc.add_paragraph('Класичний PID-регулятор обчислюється за формулою:')

doc.add_paragraph('u(t) = Kp·e(t) + Ki·∫e(t)dt + Kd·de(t)/dt', style='Quote')

doc.add_paragraph('де:')

table = doc.add_table(rows=1, cols=3)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Коефіцієнт'
hdr_cells[1].text = 'Назва'
hdr_cells[2].text = 'Призначення'

pid_coeffs = [
    ('Kp', 'Пропорційний', 'Реакція на поточну помилку'),
    ('Ki', 'Інтегральний', 'Накопичення історії помилок (усуває статичну похибку)'),
    ('Kd', 'Диференційний', 'Реакція на швидкість зміни помилки (демпфування)'),
]

for coeff, name, purpose in pid_coeffs:
    row_cells = table.add_row().cells
    row_cells[0].text = coeff
    row_cells[1].text = name
    row_cells[2].text = purpose

doc.add_paragraph()
doc.add_paragraph(
    'У методі DEC коефіцієнти Kp, Ki, Kd не є фіксованими — вони адаптуються '
    'в реальному часі за допомогою Q-learning.'
)

# ============================================================================
# 4. Q-LEARNING ДЛЯ АДАПТАЦІЇ PID-КОЕФІЦІЄНТІВ
# ============================================================================
doc.add_heading('4. Q-LEARNING ДЛЯ АДАПТАЦІЇ PID-КОЕФІЦІЄНТІВ', level=1)

doc.add_paragraph('Q-learning — це алгоритм навчання з підкріпленням, який дозволяє агенту '
                  'навчатися оптимальній поведінці через взаємодію з середовищем.')

doc.add_paragraph('Загальна схема адаптації:', style='Heading 3')

# Створення блок-схеми текстом
scheme = doc.add_paragraph()
run1 = scheme.add_run('1. Вимірювання помилки e(t)\n')
run1.bold = True
run2 = scheme.add_run('2. Дискретизація стану (small/medium/large)\n')
run2.bold = True
run3 = scheme.add_run('3. Вибір дії з Q-таблиці (які Kp, Ki, Kd обрати)\n')
run3.bold = True
run4 = scheme.add_run('4. Обчислення PID-управління з обраними коефіцієнтами\n')
run4.bold = True
run5 = scheme.add_run('5. Застосування управління до системи\n')
run5.bold = True
run6 = scheme.add_run('6. Отримання винагороди (reward)\n')
run6.bold = True
run7 = scheme.add_run('7. Оновлення Q-таблиці\n')
run7.bold = True
run8 = scheme.add_run('8. Повторення для наступного кроку')
run8.bold = True

doc.add_paragraph()
doc.add_paragraph(
    'Цей цикл виконується на кожному часовому кроці роботи системи, '
    'забезпечуючи постійну адаптацію до змін умов.'
)

doc.add_page_break()

# ============================================================================
# 5. ДИСКРЕТИЗАЦІЯ СТАНУ СИСТЕМИ
# ============================================================================
doc.add_heading('5. ДИСКРЕТИЗАЦІЯ СТАНУ СИСТЕМИ', level=1)

doc.add_paragraph('Для зменшення простору станів у Q-learning використовується дискретизація помилки:')

doc.add_paragraph('def discretize_error(error):\n'
                  '    if abs(error) < 1.0:\n'
                  '        return \'small\'\n'
                  '    elif abs(error) < 3.0:\n'
                  '        return \'medium\'\n'
                  '    else:\n'
                  '        return \'large\'', style='No Spacing')

doc.add_paragraph()
doc.add_paragraph('Класифікація станів:')

table = doc.add_table(rows=1, cols=3)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Стан'
hdr_cells[1].text = 'Діапазон помилки'
hdr_cells[2].text = 'Опис'

states_data = [
    ('small', '|e(t)| < 1.0 °C', 'Система близько до норми'),
    ('medium', '1.0 ≤ |e(t)| < 3.0 °C', 'Помітне відхилення'),
    ('large', '|e(t)| ≥ 3.0 °C', 'Критичне відхилення (атака)'),
]

for state, range_val, desc in states_data:
    row_cells = table.add_row().cells
    row_cells[0].text = state
    row_cells[1].text = range_val
    row_cells[2].text = desc

doc.add_paragraph()
doc.add_paragraph(
    'Така дискретизація дозволяє зменшити кількість станів у Q-таблиці '
    'та прискорити навчання алгоритму.'
)

# ============================================================================
# 6. ТАБЛИЦЯ ДІЙ (PID-СТРАТЕГІЇ)
# ============================================================================
doc.add_heading('6. ТАБЛИЦЯ ДІЙ (PID-СТРАТЕГІЇ)', level=1)

doc.add_paragraph('Кожна дія у Q-learning відповідає певній комбінації PID-коефіцієнтів:')

table = doc.add_table(rows=1, cols=6)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Дія'
hdr_cells[1].text = 'Kp'
hdr_cells[2].text = 'Ki'
hdr_cells[3].text = 'Kd'
hdr_cells[4].text = 'Стратегія'
hdr_cells[5].text = 'Застосування'

actions_data = [
    ('0', '0.1', '0.8', '0.1', 'Консервативна', 'Великі помилки, стабільність'),
    ('1', '0.3', '0.5', '0.2', 'Збалансована', 'Середні помилки'),
    ('2', '0.5', '0.3', '0.2', 'Агресивна', 'Швидка реакція'),
    ('3', '0.2', '0.6', '0.2', 'Помірна', 'Універсальна'),
]

for action, kp, ki, kd, strategy, usage in actions_data:
    row_cells = table.add_row().cells
    row_cells[0].text = action
    row_cells[1].text = kp
    row_cells[2].text = ki
    row_cells[3].text = kd
    row_cells[4].text = strategy
    row_cells[5].text = usage

doc.add_paragraph()
doc.add_paragraph('Пояснення коефіцієнтів:', style='Heading 3')
doc.add_paragraph('Kp (Proportional) — реакція на поточну помилку. Вищий Kp дає швидшу реакцію, але може викликати коливання.', style='List Bullet')
doc.add_paragraph('Ki (Integral) — накопичення історії помилок. Високий Ki усуває статичну похибку, але сповільнює систему.', style='List Bullet')
doc.add_paragraph('Kd (Derivative) — реакція на швидкість зміни. Допомагає демпфувати коливання.', style='List Bullet')

doc.add_page_break()

# ============================================================================
# 7. АЛГОРИТМ ВИБОРУ КОЕФІЦІЄНТІВ
# ============================================================================
doc.add_heading('7. АЛГОРИТМ ВИБОРУ КОЕФІЦІЄНТІВ', level=1)

doc.add_paragraph('Вибір дії здійснюється за ε-greedy політикою:')

doc.add_paragraph('def get_action(state, training=True):\n'
                  '    if training and np.random.random() < epsilon:\n'
                  '        return np.random.randint(len(actions))  # Дослідження\n'
                  '    else:\n'
                  '        return np.argmax(q_table[state])        # Експлуатація', style='No Spacing')

doc.add_paragraph()
doc.add_paragraph('Параметри алгоритму:')

table = doc.add_table(rows=1, cols=3)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Параметр'
hdr_cells[1].text = 'Значення'
hdr_cells[2].text = 'Призначення'

params_data = [
    ('α (alpha)', '0.1', 'Швидкість навчання: 10% нової інформації'),
    ('γ (gamma)', '0.9', 'Дисконт-фактор: 90% майбутніх винагород'),
    ('ε (epsilon)', '0.3', 'Ймовірність дослідження: 30% випадкових дій'),
]

for param, value, purpose in params_data:
    row_cells = table.add_row().cells
    row_cells[0].text = param
    row_cells[1].text = value
    row_cells[2].text = purpose

doc.add_paragraph()
doc.add_paragraph('Як це працює:', style='Heading 3')
doc.add_paragraph('Якщо випадкове число r < ε (0.3) → ВИПАДКОВА ДІЯ (дослідження). Мета: спробувати нові стратегії.', style='List Bullet')
doc.add_paragraph('Якщо r ≥ ε (0.7) → НАЙКРАЩА ДІЯ (експлуатація). Мета: використати вже вивчене.', style='List Bullet')

doc.add_paragraph()
doc.add_paragraph('Приклад:', style='Heading 3')
doc.add_paragraph('Для стану \'large\' Q-таблиця може виглядати так:', style='List Bullet')
doc.add_paragraph('q_table[\'large\'] = [-4.46, -5.20, -6.10, -5.80]', style='No Spacing')
doc.add_paragraph('argmax([-4.46, -5.20, -6.10, -5.80]) = 0 → Обирається дія 0 (консервативна стратегія)', style='List Bullet')

# ============================================================================
# 8. ФОРМУЛА ОНОВЛЕННЯ Q-ТАБЛИЦІ
# ============================================================================
doc.add_heading('8. ФОРМУЛА ОНОВЛЕННЯ Q-ТАБЛИЦІ', level=1)

doc.add_paragraph('Q-таблиця оновлюється за формулою:')

doc.add_paragraph('Q(s, a) ← Q(s, a) + α · [r + γ · max Q(s\', a\') - Q(s, a)]', style='Quote')

doc.add_paragraph('де:')

table = doc.add_table(rows=1, cols=2)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Параметр'
hdr_cells[1].text = 'Пояснення'

formula_data = [
    ('Q(s, a)', 'Поточне значення для стану s та дії a'),
    ('α (alpha)', 'Швидкість навчання (0.1)'),
    ('r', 'Винагорода після виконання дії'),
    ('γ (gamma)', 'Дисконт-фактор майбутніх винагород (0.9)'),
    ('max Q(s\', a\')', 'Найкраща оцінка для наступного стану'),
]

for param, desc in formula_data:
    row_cells = table.add_row().cells
    row_cells[0].text = param
    row_cells[1].text = desc

doc.add_paragraph()
doc.add_paragraph('Код оновлення:')
doc.add_paragraph('def update_q(state, action, reward, next_state):\n'
                  '    best_next = np.max(q_table[next_state])\n'
                  '    q_table[state][action] += alpha * (reward + gamma * best_next - q_table[state][action])', style='No Spacing')

doc.add_page_break()

# ============================================================================
# 9. ФОРМУЛА ВИНАГОРОДИ (REWARD)
# ============================================================================
doc.add_heading('9. ФОРМУЛА ВИНАГОРОДИ (REWARD)', level=1)

doc.add_paragraph('Винагорода обчислюється як баланс між точністю та економією зусиль:')

doc.add_paragraph('reward = -|error| - 0.1 · |u(t)|', style='Quote')

doc.add_paragraph('Компоненти винагороди:')

table = doc.add_table(rows=1, cols=3)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Компонент'
hdr_cells[1].text = 'Формула'
hdr_cells[2].text = 'Призначення'

reward_data = [
    ('Точність', '-|e(t)|', 'Чим менша помилка, тим краще'),
    ('Економія', '-0.1·|u(t)|', 'Менші керуючі впливи = краще'),
]

for comp, formula, purpose in reward_data:
    row_cells = table.add_row().cells
    row_cells[0].text = comp
    row_cells[1].text = formula
    row_cells[2].text = purpose

doc.add_paragraph()
doc.add_paragraph('Приклад обчислення:')
doc.add_paragraph('Нехай error = 4.5 °C, u_control = -12.0', style='List Bullet')
doc.add_paragraph('reward = -4.5 - 0.1 × 12.0 = -4.5 - 1.2 = -5.7', style='List Bullet')
doc.add_paragraph('Чим ближче до 0, тим краще! (від\'ємні значення = штраф)', style='List Bullet')

# ============================================================================
# 10. ПРИКЛАД РОБОТИ АЛГОРИТМУ
# ============================================================================
doc.add_heading('10. ПРИКЛАД РОБОТИ АЛГОРИТМУ', level=1)

doc.add_paragraph('Розглянемо перші кроки роботи алгоритму під час атаки:')

doc.add_paragraph('Крок t = 724 (початок атаки):', style='Heading 3')

table = doc.add_table(rows=1, cols=2)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Етап'
hdr_cells[1].text = 'Значення'

example_data = [
    ('1. ВИМІРЮВАННЯ', 'mean1 = 35.2 °C, mean2 = 34.8 °C, real_temp = 20.0 °C'),
    ('2. ПОМИЛКА', 'error = (35.2 + 34.8) / 2 - 20.0 = 15.0 °C'),
    ('3. ДИСКРЕТИЗАЦІЯ', 'discretize_error(15.0) → \'large\' (бо |15| > 3)'),
    ('4. ВИБІР ДІЇ', 'Q-таблиця порожня → випадна дія = 2 (агресивна)'),
    ('5. PID-КОЕФІЦІЄНТИ', 'Kp=0.5, Ki=0.3, Kd=0.2'),
    ('6. PID-ОБЧИСЛЕННЯ', 'u_pid = -(0.5×15.0 + 0.3×1.5 + 0.2×150.0) = -37.95'),
    ('7. ОБМЕЖЕННЯ', 'u_control = clip(-37.95, -15, 15) = -15.0'),
    ('8. ВИНАГОРОДА', 'reward = -|15.0| - 0.1×|15.0| = -16.5'),
    ('9. ОНОВЛЕННЯ Q', 'q_table[\'large\'][2] = 0 + 0.1×(-16.5 + 0.9×0 - 0) = -1.65'),
]

for stage, value in example_data:
    row_cells = table.add_row().cells
    row_cells[0].text = stage
    row_cells[1].text = value

doc.add_paragraph()
doc.add_paragraph('Після цього кроку дія 2 отримала негативну оцінку (-1.65), '
                  'тому в майбутньому алгоритм з меншою ймовірністю обере цю дію для стану \'large\'.')

doc.add_page_break()

# ============================================================================
# 11. РЕЗУЛЬТАТИ НАВЧАННЯ
# ============================================================================
doc.add_heading('11. РЕЗУЛЬТАТИ НАВЧАННЯ', level=1)

doc.add_paragraph('Після 362 кроків атаки (кроки 724–1085) Q-таблиця набула такого вигляду:')

table = doc.add_table(rows=1, cols=4)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Стан'
hdr_cells[1].text = 'Найкраща дія'
hdr_cells[2].text = 'Q-значення'
hdr_cells[3].text = 'Обрані коефіцієнти'

results_data = [
    ('large', '0', '-4.46', 'Kp=0.1, Ki=0.8, Kd=0.1'),
    ('medium', '0', '0.00', 'Kp=0.1, Ki=0.8, Kd=0.1'),
]

for state, action, q_val, coeffs in results_data:
    row_cells = table.add_row().cells
    row_cells[0].text = state
    row_cells[1].text = action
    row_cells[2].text = q_val
    row_cells[3].text = coeffs

doc.add_paragraph()
doc.add_paragraph('Висновок:', style='Heading 3')
doc.add_paragraph('Алгоритм навчився, що для великих помилок краще використовувати '
                  'консервативну стратегію (високий Ki=0.8, низький Kp=0.1). '
                  'Це забезпечує стабільність при сильних збуреннях (атаках).')

doc.add_paragraph()
doc.add_paragraph('Підсумкові метрики:')
doc.add_paragraph('RMSE без DEC: 2.07 °C', style='List Bullet')
doc.add_paragraph('RMSE з DEC (повна модель): 1.25 °C', style='List Bullet')
doc.add_paragraph('Покращення: 39.54%', style='List Bullet')

# ============================================================================
# 12. ПОРІВНЯННЯ ПІДХОДІВ
# ============================================================================
doc.add_heading('12. ПОРІВНЯННЯ ПІДХОДІВ', level=1)

doc.add_paragraph('Порівняння традиційного PID та Q-learning PID:')

table = doc.add_table(rows=1, cols=2)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Традиційний PID'
hdr_cells[1].text = 'Q-learning PID'

comparison_data = [
    ('Фіксовані Kp, Ki, Kd', 'Адаптивні коефіцієнти'),
    ('Налаштування вручну', 'Автоматичне навчання'),
    ('Один набір для всіх умов', 'Різні стратегії для різних станів'),
    ('Не змінюється з часом', 'Покращується з досвідом'),
    ('Не реагує на зміни', 'Адаптується до атак'),
]

for trad, ql in comparison_data:
    row_cells = table.add_row().cells
    row_cells[0].text = trad
    row_cells[1].text = ql

doc.add_page_break()

# ============================================================================
# 13. ВИСНОВКИ
# ============================================================================
doc.add_heading('13. ВИСНОВКИ', level=1)

doc.add_paragraph('Метод DEC з Q-learning адаптацією PID-коефіцієнтів демонструє такі переваги:')

p1 = doc.add_paragraph(style='List Bullet')
p1.add_run('Автоматичний підбір коефіцієнтів')
p1.add_run(' — система самостійно знаходить оптимальні Kp, Ki, Kd для різних режимів роботи без участі людини.')

p2 = doc.add_paragraph(style='List Bullet')
p2.add_run('Адаптивність до умов')
p2.add_run(' — різні стратегії для малих, середніх та великих помилок.')

p3 = doc.add_paragraph(style='List Bullet')
p3.add_run('Навчання з досвідом')
p3.add_run(' — Q-таблиця покращується з кожним кроком, зменшуючи помилку системи.')

p4 = doc.add_paragraph(style='List Bullet')
p4.add_run('Стійкість до атак')
p4.add_run(' — покращення RMSE на 39.54% порівняно з базовим методом.')

doc.add_paragraph()
doc.add_paragraph('Цей підхід може бути застосований у будь-яких системах моніторингу, '
                  'де потрібна стійкість до кібератак та автоматична адаптація параметрів регулювання.')

# ============================================================================
# ЗБЕРЕЖЕННЯ
# ============================================================================
doc.save('../data/pid.docx')
print('✅ Документ збережено: data/pid.docx')
