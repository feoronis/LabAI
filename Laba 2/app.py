import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

class SiftApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Поиск устойчивых признаков (SIFT)")
        self.root.geometry("1150x720")

        # Переменные управления
        self.mode_var = tk.StringVar(value="static")       # 'static' или 'webcam'
        self.camera_idx_var = tk.IntVar(value=0)           # Индекс камеры (0, 1, ...)
        self.obj_path_var = tk.StringVar()
        self.scene_path_var = tk.StringVar()
        self.show_markers = tk.BooleanVar(value=True)
        self.draw_matches = tk.BooleanVar(value=True)

        # OpenCV данные
        self.sift = cv2.SIFT_create()
        self.img_obj = None
        self.kp_obj, self.des_obj = None, None
        self.img_scene = None

        # Видеопоток
        self.cap = None
        self.is_running = False

        self._build_ui()

    def _draw_separator(self, parent):
        tk.Frame(parent, height=2, bd=1, relief=tk.SUNKEN).pack(fill=tk.X, pady=10)

    def _imread_unicode(self, path):
        """Считывание изображений с поддержкой кириллицы в пути."""
        try:
            return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _build_ui(self):
        # Панель управления (слева)
        sidebar = tk.Frame(self.root, width=280, padx=10, pady=10, relief=tk.GROOVE, bd=2)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(sidebar, text="Источник изображения:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(0, 5))
        tk.Radiobutton(sidebar, text="Загрузить изображение", variable=self.mode_var,
                       value="static", command=self._on_mode_change).pack(anchor=tk.W)

        # Переключатель камеры и выбор индекса
        f_cam = tk.Frame(sidebar)
        f_cam.pack(anchor=tk.W, fill=tk.X)
        tk.Radiobutton(f_cam, text="Включить веб-камеру", variable=self.mode_var,
                       value="webcam", command=self._on_mode_change).pack(side=tk.LEFT)
        self.cam_spin = tk.Spinbox(f_cam, from_=0, to=9, width=3, textvariable=self.camera_idx_var)
        self.cam_spin.pack(side=tk.LEFT, padx=5)

        self._draw_separator(sidebar)

        # Выбор образца (объекта)
        tk.Label(sidebar, text="Изображение объекта:").pack(anchor=tk.W)
        f_obj = tk.Frame(sidebar)
        f_obj.pack(fill=tk.X, pady=2)
        tk.Entry(f_obj, textvariable=self.obj_path_var, width=20).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(f_obj, text="...", command=self._load_object_dialog).pack(side=tk.RIGHT, padx=(5, 0))

        # Выбор сцены (для статичного режима)
        self.scene_lbl = tk.Label(sidebar, text="Изображение сцены:")
        self.scene_lbl.pack(anchor=tk.W, pady=(5, 0))
        self.f_scene = tk.Frame(sidebar)
        self.f_scene.pack(fill=tk.X, pady=2)
        self.scene_entry = tk.Entry(self.f_scene, textvariable=self.scene_path_var, width=20)
        self.scene_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.scene_btn = tk.Button(self.f_scene, text="...", command=self._load_scene_dialog)
        self.scene_btn.pack(side=tk.RIGHT, padx=(5, 0))

        self._draw_separator(sidebar)

        # Флаги отображения
        tk.Checkbutton(sidebar, text="Отобразить маркеры", variable=self.show_markers).pack(anchor=tk.W)
        tk.Checkbutton(sidebar, text="Соединить подобные маркеры", variable=self.draw_matches).pack(anchor=tk.W)

        # Кнопка запуска/остановки
        self.action_btn = tk.Button(sidebar, text="Выполнить поиск", command=self._process_action, bg="#e0e0e0")
        self.action_btn.pack(fill=tk.X, pady=15)

        # Поле вывода изображения
        self.canvas_label = tk.Label(self.root, bg="#1e1e1e")
        self.canvas_label.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _on_mode_change(self):
        if self.mode_var.get() == "webcam":
            self.scene_entry.config(state=tk.DISABLED)
            self.scene_btn.config(state=tk.DISABLED)
            self.cam_spin.config(state=tk.NORMAL)
            self.action_btn.config(text="Запуск камеры")
        else:
            self._stop_webcam()
            self.scene_entry.config(state=tk.NORMAL)
            self.scene_btn.config(state=tk.NORMAL)
            self.action_btn.config(text="Выполнить поиск")

    def _load_object_dialog(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp")])
        if path:
            self.obj_path_var.set(path)
            self.img_obj = self._imread_unicode(path)
            if self.img_obj is not None:
                gray = cv2.cvtColor(self.img_obj, cv2.COLOR_BGR2GRAY)
                self.kp_obj, self.des_obj = self.sift.detectAndCompute(gray, None)
            else:
                messagebox.showerror("Ошибка", "Не удалось прочитать выбранное изображение!")

    def _load_scene_dialog(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp")])
        if path:
            self.scene_path_var.set(path)
            self.img_scene = self._imread_unicode(path)
            if self.img_scene is None:
                messagebox.showerror("Ошибка", "Не удалось прочитать выбранное изображение сцены!")

    def _process_action(self):
        if self.img_obj is None or self.des_obj is None:
            messagebox.showwarning("Внимание", "Сначала выберите изображение объекта!")
            return

        if self.mode_var.get() == "static":
            if self.img_scene is None:
                messagebox.showwarning("Внимание", "Сначала выберите изображение сцены!")
                return
            result_bgr = self._match_and_localize(self.img_scene)
            self._render_image(result_bgr)
        else:
            if not self.is_running:
                try:
                    cam_id = int(self.camera_idx_var.get())
                except ValueError:
                    cam_id = 0

                # Инициализация камеры по выбранному индексу
                self.cap = cv2.VideoCapture(cam_id)
                if not self.cap.isOpened():
                    messagebox.showerror("Ошибка", f"Не удалось подключиться к камере с индексом {cam_id}.")
                    return
                self.is_running = True
                self.cam_spin.config(state=tk.DISABLED)
                self.action_btn.config(text="Остановить камеру")
                self._webcam_loop()
            else:
                self._stop_webcam()

    def _stop_webcam(self):
        self.is_running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cam_spin.config(state=tk.NORMAL)
        self.action_btn.config(text="Запуск камеры" if self.mode_var.get() == "webcam" else "Выполнить поиск")

    def _webcam_loop(self):
        if not self.is_running:
            return
        ret, frame = self.cap.read()
        if ret:
            result_bgr = self._match_and_localize(frame)
            self._render_image(result_bgr)
        self.root.after(30, self._webcam_loop)

    def _match_and_localize(self, scene_frame):
        scene_draw = scene_frame.copy()
        gray_scene = cv2.cvtColor(scene_frame, cv2.COLOR_BGR2GRAY)
        kp_scene, des_scene = self.sift.detectAndCompute(gray_scene, None)

        if des_scene is None or len(kp_scene) < 2:
            return scene_draw

        # FLANN сопоставление
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(self.des_obj, des_scene, k=2)

        # Тест отношения Лоу
        good_matches = []
        for match in matches:
            if len(match) == 2:
                m, n = match
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # Нахождение гомографии (RANSAC)
        homography_found = False
        mask = None
        if len(good_matches) >= 10:
            src_pts = np.float32([self.kp_obj[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_scene[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is not None:
                h_obj, w_obj = self.img_obj.shape[:2]
                pts = np.float32([[0, 0], [0, h_obj - 1], [w_obj - 1, h_obj - 1], [w_obj - 1, 0]]).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(pts, H)
                scene_draw = cv2.polylines(scene_draw, [np.int32(dst)], True, (0, 0, 255), 3, cv2.LINE_AA)
                homography_found = True

        if self.draw_matches.get():
            flags = cv2.DrawMatchesFlags_DEFAULT if self.show_markers.get() else cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            out_img = cv2.drawMatches(self.img_obj, self.kp_obj, scene_draw, kp_scene,
                                      good_matches, None,
                                      matchColor=(0, 255, 0),
                                      matchesMask=mask.ravel().tolist() if homography_found and mask is not None else None,
                                      flags=flags)
            return out_img
        else:
            if self.show_markers.get():
                scene_draw = cv2.drawKeypoints(scene_draw, kp_scene, None, color=(255, 0, 0))
            return scene_draw

    def _render_image(self, cv_bgr_img):
        h, w = cv_bgr_img.shape[:2]
        canvas_w = max(self.canvas_label.winfo_width(), 640)
        canvas_h = max(self.canvas_label.winfo_height(), 480)

        scale = min(canvas_w / w, canvas_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

        resized = cv2.resize(cv_bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb_img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(rgb_img))

        self.canvas_label.img_tk = img_tk
        self.canvas_label.config(image=img_tk)

    def on_close(self):
        self._stop_webcam()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = SiftApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()