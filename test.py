import os
import cv2
import numpy as np

# ==== Конфигурация ====
INPUT_DIR = "input_images"
TEMPLATE_DIR = "templates"
DEBUG_DIR = "debug"
OUTPUT_DIR = "output"
os.makedirs(DEBUG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==== Параметры ====
GLOBAL_BINARY_THRESHOLD = 120
MIN_PLATE_AREA = 2000
MAX_PLATE_AREA = 200000
MIN_ASPECT = 2.5
MAX_ASPECT = 8.0

# ==== Параметры для вырезания символов ====
# ==== Параметры для вырезания символов ====
CHAR_POSITIONS = [
    (0.108, 0.265),  # первая БУКВА (было 0.319)
    (0.223, 0.265),  # первая ЦИФРА (было 0.319)
    (0.327, 0.255),  # вторая ЦИФРА (было 0.306)
    (0.427, 0.255),  # третья ЦИФРА (было 0.306)
    (0.542, 0.255),  # вторая БУКВА (было 0.306)
    (0.638, 0.265),  # третья БУКВА (было 0.319)
    (0.765, 0.165),  # первая цифра региона (было 0.208)
    (0.846, 0.145),  # вторая цифра региона (было 0.194)
]

# УВЕЛИЧИВАЕМ РАЗМЕРЫ СИМВОЛОВ
CHAR_HEIGHT_RATIO = 0.7  # было 0.5 - увеличили высоту
CHAR_WIDTH_RATIO = 0.10  # было 0.09 - увеличили ширину

# Дополнительные смещения для расширения рамок
CHAR_MARGIN_X = 0.0  # дополнительный отступ по X
CHAR_MARGIN_Y = 0.0  # дополнительный отступ по Y


# ==== ВСЕ НЕОБХОДИМЫЕ ФУНКЦИИ ====

def binarize(gray, thresh=GLOBAL_BINARY_THRESHOLD):
    """Преобразует изображение в бинарное по заданному порогу."""
    _, bw = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return bw


def find_plate_contour(img_color, fixed_threshold):
    """Находит контур номерного знака по бинаризации и фильтрации контуров."""
    gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    bw = binarize(gray_blur, fixed_threshold)

    # морфологическая обработка для объединения контуров
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < MIN_PLATE_AREA or area > MAX_PLATE_AREA:
            continue
        aspect = w / float(h)
        if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            continue
        candidates.append((cnt, area))

    if not candidates:
        return None, bw

    # выбираем контур с максимальной площадью
    best_cnt, _ = max(candidates, key=lambda x: x[1])
    return best_cnt, bw


def improve_image_quality(plate_crop):
    """Улучшает качество изображения номерного знака."""
    # Увеличиваем разрешение
    height, width = plate_crop.shape[:2]
    plate_crop = cv2.resize(plate_crop, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)

    # Улучшаем контраст
    if len(plate_crop.shape) == 3:
        lab = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[:, :, 0])
        plate_crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        plate_crop = cv2.createCLAHE(clipLimit=2.0).apply(plate_crop)

    return plate_crop


def process_plate(img, contour):
    """Вычисляет угол поворота и вырезает область номерного знака."""
    rect = cv2.minAreaRect(contour)
    (xc, yc), (w, h), angle = rect

    if w < h:
        angle += 90  # корректировка угла
        w, h = h, w  # меняем ширину и высоту местами

    # Поворачиваем изображение с улучшенной интерполяцией
    rot_mat = cv2.getRotationMatrix2D((xc, yc), angle, 1.0)
    rotated = cv2.warpAffine(img, rot_mat, (img.shape[1], img.shape[0]),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(255, 255, 255))

    # Вырезаем номерной знак с запасом
    margin = 5
    x, y = int(xc - w / 2 - margin), int(yc - h / 2 - margin)
    w, h = int(w + 2 * margin), int(h + 2 * margin)

    # Проверяем границы
    x = max(0, x)
    y = max(0, y)
    w = min(w, rotated.shape[1] - x)
    h = min(h, rotated.shape[0] - y)

    plate_crop = rotated[y:y + h, x:x + w]

    # Улучшаем качество изображения
    plate_crop = improve_image_quality(plate_crop)

    return rotated, plate_crop


def extract_characters(plate_img, positions):
    """Вырезает символы с расширенными рамками."""
    height, width = plate_img.shape[:2]
    characters = []

    for i, (rel_x, rel_y) in enumerate(positions):
        # Основные символы (1-6)
        if i < 6:
            char_width = int(width * CHAR_WIDTH_RATIO)
            char_height = int(height * CHAR_HEIGHT_RATIO)
        else:
            # Символы региона (7-8)
            char_width = int(width * (CHAR_WIDTH_RATIO * 0.9))  # немного уже
            char_height = int(height * (CHAR_HEIGHT_RATIO * 0.8))  # немного короче

        # Добавляем отступы
        margin_x = int(width * CHAR_MARGIN_X)
        margin_y = int(height * CHAR_MARGIN_Y)

        x = int(width * rel_x) - margin_x
        y = int(height * rel_y) - margin_y

        # Увеличиваем размер области с учетом отступов
        char_width += margin_x * 2
        char_height += margin_y * 2

        # Проверяем границы
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + char_width)
        y2 = min(height, y + char_height)

        if x2 > x1 and y2 > y1:
            char_img = plate_img[y1:y2, x1:x2]
            characters.append(char_img)
            # Сохраняем каждый символ для отладки
            cv2.imwrite(os.path.join(DEBUG_DIR, f"char_{i + 1}_expanded.png"), char_img)
        else:
            characters.append(None)
            print(f"Предупреждение: символ {i + 1} выходит за границы")

    return characters


def debug_final_positions(plate_img, positions):
    """Показывает финальные позиции символов с расширенными рамками."""
    debug_img = plate_img.copy()
    height, width = debug_img.shape[:2]

    for i, (rel_x, rel_y) in enumerate(positions):
        if i < 6:
            char_width = int(width * CHAR_WIDTH_RATIO)
            char_height = int(height * CHAR_HEIGHT_RATIO)
        else:
            char_width = int(width * (CHAR_WIDTH_RATIO * 0.9))
            char_height = int(height * (CHAR_HEIGHT_RATIO * 0.8))

        # Добавляем отступы
        margin_x = int(width * CHAR_MARGIN_X)
        margin_y = int(height * CHAR_MARGIN_Y)

        x = int(width * rel_x) - margin_x
        y = int(height * rel_y) - margin_y
        char_width += margin_x * 2
        char_height += margin_y * 2

        # Рисуем прямоугольник
        cv2.rectangle(debug_img, (x, y), (x + char_width, y + char_height), (0, 255, 0), 2)
        cv2.putText(debug_img, str(i + 1), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imwrite(os.path.join(DEBUG_DIR, "final_positions_expanded.png"), debug_img)
    print("Проверочное изображение с расширенными рамками сохранено: final_positions_expanded.png")
    return debug_img


def load_templates():
    """Загружает шаблоны символов."""
    templates = {}

    # Проверяем существование папки с шаблонами
    if not os.path.exists(TEMPLATE_DIR):
        print(f"Папка {TEMPLATE_DIR} не существует!")
        return templates

    # Загружаем все PNG файлы из папки templates
    for template_file in os.listdir(TEMPLATE_DIR):
        if template_file.lower().endswith('.png'):
            char_name = os.path.splitext(template_file)[0]
            template_path = os.path.join(TEMPLATE_DIR, template_file)

            template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            if template is not None:
                templates[char_name] = template
                print(f"Загружен шаблон: {char_name}")

    print(f"Всего загружено шаблонов: {len(templates)}")
    return templates


def analyze_digit_features(char_binary):
    """Анализирует особенности цифры для лучшего распознавания."""
    height, width = char_binary.shape

    # Вычисляем гистограммы
    col_hist = np.sum(char_binary == 255, axis=0)  # горизонтальная проекция
    row_hist = np.sum(char_binary == 255, axis=1)  # вертикальная проекция

    features = {
        'width': width,
        'height': height,
        'aspect_ratio': width / height if height > 0 else 0,
        'white_pixels': np.sum(char_binary == 255),
        'col_hist_peaks': len([i for i in range(1, len(col_hist) - 1)
                               if col_hist[i] > col_hist[i - 1] and col_hist[i] > col_hist[i + 1]]),
        'row_hist_peaks': len([i for i in range(1, len(row_hist) - 1)
                               if row_hist[i] > row_hist[i - 1] and row_hist[i] > row_hist[i + 1]])
    }
    return features


def distinguish_confusing_digits(char_binary, candidate1, candidate2, score1, score2):
    """Пытается различить сложные пары цифр по особенностям."""
    features = analyze_digit_features(char_binary)
    height, width = char_binary.shape

    # 1 vs 7
    if {candidate1, candidate2} == {'1', '7'}:
        # У цифры 1 обычно один ярко выраженный пик в горизонтальной проекции
        if features['col_hist_peaks'] == 1:
            return '1', score1 + 0.1
        else:
            return '7', score2 + 0.1

    # 8 vs 9
    elif {candidate1, candidate2} == {'8', '9'}:
        # У цифры 8 обычно два пика в вертикальной проекции
        if features['row_hist_peaks'] >= 2:
            return '8', score1 + 0.1
        else:
            return '9', score2 + 0.1

    # 0 vs 8
    elif {candidate1, candidate2} == {'0', '8'}:
        # У цифры 0 обычно отверстие в центре
        center_h, center_w = height // 2, width // 2
        if center_h - 5 >= 0 and center_w - 5 >= 0 and center_h + 5 < height and center_w + 5 < width:
            center_region = char_binary[center_h - 5:center_h + 5, center_w - 5:center_w + 5]
            if np.mean(center_region) < 50:  # темный центр
                return '0', score1 + 0.1
            else:
                return '8', score2 + 0.1

    return candidate1, score1  # не смогли различить


def recognize_character(char_img, templates, char_type, char_index):
    """Улучшенное распознавание символов с анализом особенностей цифр."""
    if char_img is None or char_img.size == 0:
        return "?"

    # Преобразуем в grayscale
    if len(char_img.shape) == 3:
        char_gray = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)
    else:
        char_gray = char_img

    # Улучшаем контраст
    char_gray = cv2.equalizeHist(char_gray)
    char_gray = cv2.GaussianBlur(char_gray, (3, 3), 0)

    # Пробуем разные методы бинаризации
    _, binary_otsu = cv2.threshold(char_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_adaptive = cv2.adaptiveThreshold(char_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 11, 2)

    # Выбираем бинаризацию с лучшим соотношением белых/черных пикселей
    otsu_white_ratio = np.sum(binary_otsu == 255) / binary_otsu.size
    adaptive_white_ratio = np.sum(binary_adaptive == 255) / binary_adaptive.size

    # Для символов обычно 20-50% белых пикселей
    if 0.2 <= otsu_white_ratio <= 0.5:
        char_binary = binary_otsu
    elif 0.2 <= adaptive_white_ratio <= 0.5:
        char_binary = binary_adaptive
    else:
        char_binary = binary_otsu  # fallback

    # Морфологическая обработка для очистки шума
    kernel = np.ones((2, 2), np.uint8)
    char_binary = cv2.morphologyEx(char_binary, cv2.MORPH_CLOSE, kernel)
    char_binary = cv2.morphologyEx(char_binary, cv2.MORPH_OPEN, kernel)

    # Сохраняем для отладки
    cv2.imwrite(os.path.join(DEBUG_DIR, f"char_{char_index}_binary.png"), char_binary)

    best_match = "?"
    best_score = -1
    second_best = "?"
    second_score = -1

    # СТРОГОЕ РАЗДЕЛЕНИЕ НА БУКВЫ И ЦИФРЫ
    if char_type == "letter":
        possible_chars = [c for c in templates.keys() if c in 'АВЕКМНОРСТУХ']
    else:
        possible_chars = [c for c in templates.keys() if c in '0123456789']

    for char in possible_chars:
        template = templates[char]

        # Масштабируем шаблон под размер символа
        scale_h = char_binary.shape[0] / template.shape[0]
        scale_w = char_binary.shape[1] / template.shape[1]
        scale = min(scale_h, scale_w) * 0.85

        new_w = max(10, int(template.shape[1] * scale))
        new_h = max(10, int(template.shape[0] * scale))

        if new_w > 0 and new_h > 0:
            scaled_template = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Пробуем разные методы сравнения
            methods = [cv2.TM_CCOEFF_NORMED, cv2.TM_CCORR_NORMED]

            for method in methods:
                try:
                    result = cv2.matchTemplate(char_binary, scaled_template, method)
                    _, max_val, _, _ = cv2.minMaxLoc(result)

                    if max_val > best_score:
                        second_best = best_match
                        second_score = best_score
                        best_score = max_val
                        best_match = char
                    elif max_val > second_score:
                        second_score = max_val
                        second_best = char
                except Exception as e:
                    continue

    # Логика для сложных случаев (только для цифр)
    final_match = best_match
    final_score = best_score

    if char_type == "digit" and best_match != "?" and second_best != "?":
        # Если разница между лучшим и вторым результатом маленькая
        if best_score - second_score < 0.15:
            # Сложные пары цифр
            confusing_pairs = [('1', '7'), ('7', '1'), ('8', '9'), ('9', '8'),
                               ('3', '8'), ('5', '6'), ('0', '8')]

            if (best_match, second_best) in confusing_pairs or (second_best, best_match) in confusing_pairs:
                print(
                    f"⚠ Символ {char_index}: неопределенность {best_match}({best_score:.3f}) vs {second_best}({second_score:.3f})")

                # Пытаемся различить по особенностям
                new_match, new_score = distinguish_confusing_digits(char_binary, best_match, second_best, best_score,
                                                                    second_score)
                if new_match != best_match:
                    print(f"⚠ Символ {char_index}: изменен с {best_match} на {new_match} по особенностям")
                    final_match = new_match
                    final_score = new_score

    print(f"Символ {char_index} ({char_type}): '{final_match}' оценка {final_score:.3f}")

    # Повышаем пороги для лучшей точности
    if char_type == "letter":
        threshold = 0.25
    else:
        threshold = 0.35

    if final_score > threshold:
        return final_match
    else:
        return "?"

def recognize_plate_number(plate_img, templates):
    """Распознает номерной знак в формате: буква-цифра-цифра-цифра-буква-буква-цифра-цифра"""
    characters = extract_characters(plate_img, CHAR_POSITIONS)

    debug_final_positions(plate_img, CHAR_POSITIONS)

    if len(characters) != 8:
        print(f"Предупреждение: вырезано {len(characters)} символов")
        return "ОШИБКА"

    # ПРАВИЛЬНЫЙ формат: буква-цифра-цифра-цифра-буква-буква-цифра-цифра
    char_types = ["letter", "digit", "digit", "digit", "letter", "letter", "digit", "digit"]

    print(f"Правильный формат: символ 1=БУКВА, 2-4=ЦИФРЫ, 5-6=БУКВЫ, 7-8=ЦИФРЫ")

    result = ""

    for i, (char_img, char_type) in enumerate(zip(characters, char_types)):
        if char_img is not None:
            recognized_char = recognize_character(char_img, templates, char_type, i + 1)
            result += recognized_char
        else:
            result += "?"

    return result


def validate_plate_number(plate_text):
    """Проверяет валидность распознанного номера в формате А123БВ 97"""
    if len(plate_text) != 8:
        return False

    # Формат: буква-цифра-цифра-цифра-буква-буква-цифра-цифра
    letter1 = plate_text[0]  # первая буква
    digits = plate_text[1:4]  # три цифры
    letters2 = plate_text[4:6]  # две буквы
    region = plate_text[6:8]  # две цифры региона

    # Проверяем что первый символ - буква
    valid_letters = 'АВЕКМНОРСТУХ'
    if letter1 not in valid_letters and letter1 != '?':
        return False

    # Проверяем что следующие три - цифры
    for digit in digits:
        if digit not in '0123456789' and digit != '?':
            return False

    # Проверяем что следующие две - буквы
    for letter in letters2:
        if letter not in valid_letters and letter != '?':
            return False

    # Проверяем что регион - цифры
    for reg in region:
        if reg not in '0123456789' and reg != '?':
            return False

    return True

def draw_result(original_img, plate_img, plate_text, output_path):
    """Рисует исходное изображение с распознанным номером."""
    # Создаем результирующее изображение
    h1, w1 = original_img.shape[:2]
    h2, w2 = plate_img.shape[:2]

    # Вычисляем высоту для текста
    total_height = h1 + h2 + 100
    total_width = max(w1, w2)

    result_img = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255

    # Размещаем исходное изображение
    result_img[0:h1, 0:w1] = original_img

    # Размещаем вырезанный номерной знак
    result_img[h1 + 20:h1 + 20 + h2, 0:w2] = plate_img

    # Добавляем текст
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2
    thickness = 3
    text_color = (0, 0, 0)

    # Вычисляем позицию для текста
    text_size = cv2.getTextSize(plate_text, font, font_scale, thickness)[0]
    text_x = (total_width - text_size[0]) // 2
    text_y = h1 + h2 + 80

    cv2.putText(result_img, plate_text, (text_x, text_y), font, font_scale, text_color, thickness)

    # Сохраняем результат
    cv2.imwrite(output_path, result_img)
    print(f"Результат сохранен: {output_path}")

    return result_img


def load_templates():
    """Загружает шаблоны с латинскими названиями и маппингом на русские буквы."""
    templates = {}

    if not os.path.exists(TEMPLATE_DIR):
        print(f"❌ Папка {TEMPLATE_DIR} не существует!")
        return templates

    print(f"🔍 Ищем шаблоны в папке: {TEMPLATE_DIR}")

    # Маппинг латинских названий на русские буквы
    latin_to_russian = {
        'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н',
        'K': 'К', 'M': 'М', 'O': 'О', 'P': 'Р', 'T': 'Т',
        'X': 'Х', 'Y': 'У'
    }

    found_letters = []
    found_digits = []

    for template_file in os.listdir(TEMPLATE_DIR):
        if template_file.lower().endswith('.png'):
            latin_name = os.path.splitext(template_file)[0]
            template_path = os.path.join(TEMPLATE_DIR, template_file)

            template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            if template is not None:
                # Если это буква - используем русское название, иначе оставляем как есть
                if latin_name in latin_to_russian:
                    russian_name = latin_to_russian[latin_name]
                    templates[russian_name] = template
                    found_letters.append(russian_name)
                    print(f"✅ Буква: '{latin_name}.png' -> '{russian_name}'")
                else:
                    templates[latin_name] = template
                    if latin_name in '0123456789':
                        found_digits.append(latin_name)
                        print(f"✅ Цифра: {latin_name}")
                    else:
                        print(f"⚠ Дополнительный символ: {latin_name}")
            else:
                print(f"❌ Ошибка загрузки: {template_file}")

    print(f"\n📊 ИТОГ:")
    print(f"📝 Русские буквы: {len(found_letters)} - {sorted(found_letters)}")
    print(f"🔢 Цифры: {len(found_digits)} - {sorted(found_digits)}")

    return templates

# ==== ОСНОВНАЯ ПРОГРАММА ====
def main():
    templates = load_templates()
    if not templates:
        print("❌ Не загружены шаблоны! Создайте папку 'templates' с PNG файлами символов.")
        return

    # Проверяем что есть и буквы и цифры
    letters = [c for c in templates.keys() if c in 'АВЕКМНОРСТУХ']
    digits = [c for c in templates.keys() if c in '0123456789']

    if not letters:
        print("❌ ВНИМАНИЕ: не загружены шаблоны БУКВ!")
        print("Создайте файлы: А.png, В.png, Е.png, К.png, М.png, Н.png, О.png, Р.png, С.png, Т.png, У.png, Х.png")
        return

    if not digits:
        print("❌ ВНИМАНИЕ: не загружены шаблоны ЦИФР!")
        return

    print(f"✅ Готовы к работе: {len(letters)} букв, {len(digits)} цифр")

    templates = load_templates()
    if not templates:
        print("Не загружены шаблоны! Создайте папку 'templates' с PNG файлами символов.")
        return

    # Берем ТОЛЬКО первые 3 изображения
    all_filenames = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    all_filenames.sort()

    # Берем только первые 3 файла
    filenames = all_filenames[:3]

    print(f"Обрабатываем РОВНО 3 изображения: {filenames}")

    successful_recognitions = 0

    for idx, fname in enumerate(filenames, 1):
        print(f"\n--- Обработка {fname} ({idx}/3) ---")

        img = cv2.imread(os.path.join(INPUT_DIR, fname))
        if img is None:
            print(f"Ошибка загрузки: {fname}")
            continue

        # Этап 1: Находим контур номерного знака
        contour, bw = find_plate_contour(img, GLOBAL_BINARY_THRESHOLD)
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{idx}_bw.png"), bw)

        if contour is not None:
            # Этап 2: Поворачиваем и вырезаем номер
            rotated, plate_crop = process_plate(img, contour)

            # Сохраняем промежуточные результаты
            out = img.copy()
            cv2.drawContours(out, [contour], -1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{idx}_contour.png"), out)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{idx}_plate.png"), plate_crop)

            # Этапы 3-5: Распознаем номер
            plate_text = recognize_plate_number(plate_crop, templates)
            print(f"Распознанный номер: {plate_text}")

            # Проверяем валидность
            if validate_plate_number(plate_text):
                print(f"✓ Номер валиден: {plate_text}")
            else:
                print(f"⚠ Номер невалиден: {plate_text}")

            # Создаем финальный результат
            output_path = os.path.join(OUTPUT_DIR, f"result_{fname}")
            draw_result(img, plate_crop, plate_text, output_path)

            # Проверяем успешность распознавания
            if "?" not in plate_text and validate_plate_number(plate_text):
                successful_recognitions += 1
                print("✓ Успешное распознавание")
            else:
                print("✗ Неполное распознавание")

        else:
            print(f"Не найден контур номерного знака")

    # Итоговый отчет
    print("\n" + "=" * 50)
    print("ИТОГОВЫЙ ОТЧЕТ")
    print("=" * 50)
    print(f"Успешно распознано: {successful_recognitions} из 3")

    if successful_recognitions >= 3:
        print("✓ ЭКЗАМЕН СДАН! Распознано достаточно номеров.")
    else:
        print("✗ ЭКЗАМЕН НЕ СДАН! Необходимо распознать минимум 3 номера.")

if __name__ == "__main__":
    main()