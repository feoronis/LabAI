import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract

# ----------------------------------------------------------------------
# НАСТРОЙКА ПУТИ К TESSERACT (для Windows)
# ----------------------------------------------------------------------
TESSERACT_EXE_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_EXE_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE_PATH


def equalize_contour_complex(contour, target_points=64):
    pts = contour.reshape(-1, 2)
    n = len(pts)
    if n < 2:
        return contour

    complex_pts = np.array([p[0] + 1j * p[1] for p in pts], dtype=np.complex128)
    new_points = np.zeros(target_points, dtype=np.complex128)

    for i in range(target_points):
        index = float(i) * (n - 1) / (target_points - 1)
        j = int(index)
        k = index - j
        if j + 1 < n:
            new_points[i] = complex_pts[j] * (1.0 - k) + complex_pts[j + 1] * k
        else:
            new_points[i] = complex_pts[j]

    equalized = np.array([[[int(round(pt.real)), int(round(pt.imag))]] for pt in new_points], dtype=np.int32)
    return equalized


def get_cyrillic_font(font_size=16):
    candidates = [
        os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", "arial.ttf"),
        "arial.ttf",
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except IOError:
                continue
    return ImageFont.load_default()


def draw_boxes_and_labels(base_img, ocr_data, font_size=15):
    img_pil = Image.fromarray(cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = get_cyrillic_font(font_size)

    n_boxes = len(ocr_data['text'])
    for i in range(n_boxes):
        text = ocr_data['text'][i].strip()
        conf = int(ocr_data['conf'][i])

        # Пропускаем пустые блоки и элементы с крайне низкой уверенностью
        if len(text) == 0 or conf < 30:
            continue

        x = ocr_data['left'][i]
        y = ocr_data['top'][i]
        w = ocr_data['width'][i]
        h = ocr_data['height'][i]

        # 1. Зеленая рамка вокруг распознанного объекта (слова)
        draw.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=2)

        # Вычисляем размеры надписи
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        # 2. Выбираем позицию: сверху рамки; если не помещается — снизу
        padding = 2
        if y - th - 6 >= 0:
            bg_top = y - th - 6
            bg_bottom = y
            text_pos = (x + padding, bg_top + 1)
        else:
            bg_top = y + h
            bg_bottom = y + h + th + 6
            text_pos = (x + padding, bg_top + 2)

        # Контрастная плашка-подложка под текст
        draw.rectangle([x, bg_top, x + tw + padding * 2 + 4, bg_bottom], fill=(0, 140, 255))
        # Распознанный текст белым цветом
        draw.text(text_pos, text, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def build_pipeline_dashboard(steps_dict, target_w=600):
    thumbnails = []
    for title, img in steps_dict.items():
        if len(img.shape) == 2:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = img.copy()

        h, w = img_bgr.shape[:2]
        new_w = target_w // 2
        new_h = int(h * (new_w / w))
        resized = cv2.resize(img_bgr, (new_w, new_h))

        # Подпись этапа
        cv2.putText(resized, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        thumbnails.append(resized)

    # Приводим попарно к одной высоте для сетки 2x2
    max_h1 = max(thumbnails[0].shape[0], thumbnails[1].shape[0])
    max_h2 = max(thumbnails[2].shape[0], thumbnails[3].shape[0])

    t0 = cv2.copyMakeBorder(thumbnails[0], 0, max_h1 - thumbnails[0].shape[0], 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    t1 = cv2.copyMakeBorder(thumbnails[1], 0, max_h1 - thumbnails[1].shape[0], 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    t2 = cv2.copyMakeBorder(thumbnails[2], 0, max_h2 - thumbnails[2].shape[0], 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    t3 = cv2.copyMakeBorder(thumbnails[3], 0, max_h2 - thumbnails[3].shape[0], 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    row1 = np.hstack([t0, t1])
    row2 = np.hstack([t2, t3])
    dashboard = np.vstack([row1, row2])
    return dashboard


def main():
    print("=" * 60)
    print("КОМПЬЮТЕРНОЕ ЗРЕНИЕ & TESSERACT OCR")
    print("=" * 60)

    image_path = input("Введите путь к изображению: ").strip().strip('"')
    if not os.path.exists(image_path):
        print(f"Ошибка: файл '{image_path}' не найден.")
        return

    print("\nВыберите язык распознавания:")
    print("1 - Русский (rus)")
    print("2 - Английский (eng)")
    print("3 - Русский + Английский (rus+eng)")
    lang_choice = input("Выбор (1/2/3, по умолчанию 3): ").strip()
    ocr_lang = {"1": "rus", "2": "eng"}.get(lang_choice, "rus+eng")

    # =========================================================================
    # ВЫПОЛНЕНИЕ ПАЙПЛАЙНА ОБРАБОТКИ
    # =========================================================================
    src = cv2.imread(image_path)
    if src is None:
        print("Ошибка: не удалось прочитать изображение.")
        return

    # 1. Оттенки серого
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    # 2. Бинаризация (Оцу)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Удаление шумов (морфология)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    denoised = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # 4. Поиск и фильтрация контуров
    contours, _ = cv2.findContours(denoised, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 25]

    # 5. Уравнивание контуров по методичке (к 64 точкам)
    equalized_contours = [equalize_contour_complex(cnt, 64) for cnt in filtered_contours]

    # Отрисовка уравненных контуров для демонстрации промежуточного этапа
    eq_vis = src.copy()
    cv2.polylines(eq_vis, equalized_contours, isClosed=True, color=(0, 0, 255), thickness=1)

    # 6. Распознавание Tesseract (получение координат слов и текста)
    ocr_data = pytesseract.image_to_data(gray, lang=ocr_lang, output_type=pytesseract.Output.DICT)
    full_text = pytesseract.image_to_string(gray, lang=ocr_lang).strip()

    # 7. Формирование готового результирующего изображения с квадратиками и текстом над ними
    final_result_img = draw_boxes_and_labels(src, ocr_data)

    # 8. Создание панели промежуточных шагов
    intermediate_dashboard = build_pipeline_dashboard({
        "1. Grayscale": gray,
        "2. Binary (Otsu)": binary,
        "3. Denoised": denoised,
        "4. Equalized Contours": eq_vis
    })

    # =========================================================================
    # ВЫВОД В КОНСОЛЬ И СОХРАНЕНИЕ
    # =========================================================================
    print("\n" + "=" * 50)
    print(f"РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ В КОНСОЛИ ({ocr_lang}):")
    print("=" * 50)
    print(full_text if full_text else "[Текст не обнаружен]")
    print("=" * 50)

    # Сохраняем готовые результаты в файлы
    cv2.imwrite("ocr_result_labeled.png", final_result_img)
    cv2.imwrite("intermediate_steps.png", intermediate_dashboard)
    print("\nИтоговые файлы сохранены:")
    print(" - 'ocr_result_labeled.png' (Рамки с текстом)")
    print(" - 'intermediate_steps.png' (Промежуточные этапы)")

    cv2.namedWindow("Final Result: Bounding Boxes with Text (Part 2)", cv2.WINDOW_NORMAL)

    cv2.resizeWindow("Final Result: Bounding Boxes with Text (Part 2)", 1100, 740)
    # Отображаем сразу готовый результат и панель этапов
    cv2.imshow("Intermediate Pipeline Steps (Part 1)", intermediate_dashboard)
    cv2.imshow("Final Result: Bounding Boxes with Text (Part 2)", final_result_img)

    print("\nОкна с результатом открыты. Нажмите любую клавишу в окне изображения для выхода.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()