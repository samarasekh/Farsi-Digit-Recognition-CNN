import os
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk

TRAIN_PATH = ""
TEST_PATH = ""

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "handwritten_farsi_cnn.keras")
tf.random.set_seed(42)
np.random.seed(42)
IMG_SIZE = 28
BATCH_SIZE = 32
CLASS_NAMES = [f"class_{i}" for i in range(10)]



# -------------------------------
# آماده‌سازی تصویر
# -------------------------------
def preprocess_image(path):
    img = Image.open(path).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)


# -------------------------------
# ساخت شبکه عصبی CNN
# -------------------------------
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# -------------------------------
# رابط گرافیکی
# -------------------------------
class DigitRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("تشخیص اعداد دست‌نویس فارسی با هوش مصنوعی")
        self.root.geometry("950x750")
        self.root.minsize(650, 450)

        self.events = queue.Queue()
        self.model = None
        self.selected_image = None
        self.photo = None

        self.train_path = tk.StringVar(value=TRAIN_PATH)
        self.test_path = tk.StringVar(value=TEST_PATH)
        self.epochs = tk.StringVar(value="10")

        self.create_scrollable_page()
        self.create_interface()

        self.root.after(100, self.process_events)

    # ---------------------------
    # ساخت صفحه قابل اسکرول
    # ---------------------------
    def create_scrollable_page(self):
        self.container = ttk.Frame(self.root)
        self.container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(self.container, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(
            self.container,
            orient="vertical",
            command=self.canvas.yview
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.content_frame = ttk.Frame(self.canvas)
        self.canvas_window = self.canvas.create_window(
            (0, 0),
            window=self.content_frame,
            anchor="nw"
        )

        self.content_frame.bind("<Configure>", self.update_scroll_region)
        self.canvas.bind("<Configure>", self.update_canvas_width)

        # اسکرول با چرخ موس فقط هنگامی که نشانگر روی صفحه برنامه است
        self.canvas.bind_all("<MouseWheel>", self.on_mousewheel)
        self.canvas.bind_all("<Button-4>", self.on_mousewheel)
        self.canvas.bind_all("<Button-5>", self.on_mousewheel)

    def update_scroll_region(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def update_canvas_width(self, event):
        self.canvas.itemconfigure(self.canvas_window, width=event.width)

    def on_mousewheel(self, event):
        # ویندوز و مک
        if getattr(event, "num", None) == 4:
            self.canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self.canvas.yview_scroll(1, "units")
        elif getattr(event, "delta", 0):
            self.canvas.yview_scroll(int(-event.delta / 120), "units")

    # ---------------------------
    # طراحی رابط
    # ---------------------------
    def create_interface(self):
        title = tk.Label(
            self.content_frame,
            text="سیستم تشخیص اعداد دست‌نویس فارسی",
            font=("Tahoma", 20, "bold"),
            fg="#174A7E"
        )
        title.pack(pady=15)

        # انتخاب مسیرها
        path_frame = ttk.LabelFrame(
            self.content_frame,
            text="مسیر مجموعه داده‌ها"
        )
        path_frame.pack(fill="x", padx=20, pady=10)
        path_frame.columnconfigure(1, weight=1)

        ttk.Label(path_frame, text="پوشه Train:").grid(
            row=0, column=0, padx=8, pady=8
        )
        ttk.Entry(
            path_frame,
            textvariable=self.train_path
        ).grid(row=0, column=1, padx=8, pady=8, sticky="ew")
        ttk.Button(
            path_frame,
            text="انتخاب",
            command=self.select_train
        ).grid(row=0, column=2, padx=8, pady=8)

        ttk.Label(path_frame, text="پوشه Test:").grid(
            row=1, column=0, padx=8, pady=8
        )
        ttk.Entry(
            path_frame,
            textvariable=self.test_path
        ).grid(row=1, column=1, padx=8, pady=8, sticky="ew")
        ttk.Button(
            path_frame,
            text="انتخاب",
            command=self.select_test
        ).grid(row=1, column=2, padx=8, pady=8)

        # تنظیمات آموزش
        setting_frame = ttk.LabelFrame(
            self.content_frame,
            text="تنظیمات شبکه عصبی"
        )
        setting_frame.pack(fill="x", padx=20, pady=8)

        ttk.Label(setting_frame, text="تعداد Epoch:").pack(
            side="left", padx=10, pady=10
        )
        ttk.Entry(
            setting_frame,
            textvariable=self.epochs,
            width=8
        ).pack(side="left")

        self.train_button = ttk.Button(
            setting_frame,
            text="شروع آموزش شبکه عصبی",
            command=self.start_training
        )
        self.train_button.pack(side="left", padx=25, pady=10)

        # وضعیت مراحل
        status_frame = ttk.LabelFrame(
            self.content_frame,
            text="مراحل اجرای برنامه"
        )
        status_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self.status = tk.Label(
            status_frame,
            text="آماده شروع",
            font=("Tahoma", 11),
            fg="blue"
        )
        self.status.pack(pady=8)

        self.progress = ttk.Progressbar(
            status_frame,
            mode="indeterminate"
        )
        self.progress.pack(fill="x", padx=15, pady=5)

        self.log_box = tk.Text(
            status_frame,
            height=13,
            font=("Consolas", 10),
            wrap="word"
        )
        self.log_box.pack(fill="both", expand=True, padx=10, pady=10)

        # بخش آزمایش تصویر جدید
        test_frame = ttk.LabelFrame(
            self.content_frame,
            text="آزمایش با تصویر جدید"
        )
        test_frame.pack(fill="x", padx=20, pady=10)

        ttk.Button(
            test_frame,
            text="انتخاب تصویر عدد",
            command=self.select_image
        ).pack(pady=10)

        self.image_label = tk.Label(
            test_frame,
            text="هنوز تصویری انتخاب نشده است",
            font=("Tahoma", 11)
        )
        self.image_label.pack(pady=5)

        self.predict_button = ttk.Button(
            test_frame,
            text="تشخیص عدد",
            command=self.predict_digit,
            state="disabled"
        )
        self.predict_button.pack(pady=8)

        self.result_label = tk.Label(
            test_frame,
            text="نتیجه تشخیص در این قسمت نمایش داده می‌شود",
            font=("Tahoma", 15, "bold"),
            fg="green"
        )
        self.result_label.pack(pady=10)

    # ---------------------------
    # انتخاب پوشه‌ها
    # ---------------------------
    def select_train(self):
        path = filedialog.askdirectory(title="انتخاب پوشه Train")
        if path:
            self.train_path.set(path)

    def select_test(self):
        path = filedialog.askdirectory(title="انتخاب پوشه Test")
        if path:
            self.test_path.set(path)

    # ---------------------------
    # نمایش پیام
    # ---------------------------
    def log(self, message):
        self.log_box.insert(tk.END, str(message) + "\n")
        self.log_box.see(tk.END)

    # ---------------------------
    # شروع آموزش
    # ---------------------------
    def start_training(self):
        if not os.path.isdir(self.train_path.get()):
            messagebox.showerror("خطا", "پوشه Train پیدا نشد!")
            return

        if not os.path.isdir(self.test_path.get()):
            messagebox.showerror("خطا", "پوشه Test پیدا نشد!")
            return

        try:
            epochs = int(self.epochs.get())
            if epochs < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "خطا",
                "تعداد Epoch باید یک عدد صحیح مثبت باشد."
            )
            return

        self.train_button.config(state="disabled")
        self.predict_button.config(state="disabled")
        self.log_box.delete("1.0", tk.END)
        self.status.config(text="در حال آماده‌سازی داده‌ها...", fg="blue")
        self.progress.start(10)

        thread = threading.Thread(
            target=self.training_process,
            args=(epochs,),
            daemon=True
        )
        thread.start()

    # ---------------------------
    # فرایند آموزش در پس‌زمینه
    # ---------------------------
    def training_process(self, epochs):
        try:
            self.events.put(("log", "مرحله 1: بارگذاری تصاویر آموزش"))

            train_data = tf.keras.utils.image_dataset_from_directory(
                self.train_path.get(),
                labels="inferred",
                label_mode="int",
                class_names=CLASS_NAMES,
                color_mode="grayscale",
                image_size=(28, 28),
                batch_size=BATCH_SIZE,
                validation_split=0.2,
                subset="training",
                seed=42,
                shuffle=True
            )

            self.events.put(("log", "مرحله 2: بارگذاری داده‌های اعتبارسنجی"))

            validation_data = tf.keras.utils.image_dataset_from_directory(
                self.train_path.get(),
                labels="inferred",
                label_mode="int",
                class_names=CLASS_NAMES,
                color_mode="grayscale",
                image_size=(28, 28),
                batch_size=BATCH_SIZE,
                validation_split=0.2,
                subset="validation",
                seed=42,
                shuffle=False
            )

            self.events.put(("log", "مرحله 3: نرمال‌سازی تصاویر"))

            def normalize(x, y):
                x = tf.cast(x, tf.float32) / 255.0
                return x, y

            train_data = train_data.map(normalize).prefetch(tf.data.AUTOTUNE)
            validation_data = validation_data.map(normalize).prefetch(tf.data.AUTOTUNE)

            self.events.put(("log", "مرحله 4: ساخت شبکه عصبی CNN"))
            model = build_model()
            model.summary(
                print_fn=lambda line: self.events.put(("log", line))
            )

            app = self

            class TrainingCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    logs = logs or {}
                    app.events.put((
                        "log",
                        f"Epoch {epoch + 1}: "
                        f"Accuracy = {logs.get('accuracy', 0):.4f} | "
                        f"Val Accuracy = {logs.get('val_accuracy', 0):.4f} | "
                        f"Loss = {logs.get('loss', 0):.4f}"
                    ))

            self.events.put(("log", "مرحله 5: شروع آموزش شبکه عصبی"))
            model.fit(
                train_data,
                validation_data=validation_data,
                epochs=epochs,
                callbacks=[TrainingCallback()],
                verbose=0
            )

            self.events.put(("log", "مرحله 6: ارزیابی مدل با داده‌های Test"))
            test_data = tf.keras.utils.image_dataset_from_directory(
                self.test_path.get(),
                labels="inferred",
                label_mode="int",
                class_names=CLASS_NAMES,
                color_mode="grayscale",
                image_size=(28, 28),
                batch_size=BATCH_SIZE,
                shuffle=False
            )
            test_data = test_data.map(normalize).prefetch(tf.data.AUTOTUNE)

            loss, accuracy = model.evaluate(test_data, verbose=0)
            self.events.put((
                "log",
                f"دقت روی داده‌های Test: {accuracy * 100:.2f}%"
            ))
            self.events.put(("log", f"خطای مدل: {loss:.4f}"))

            self.events.put(("log", "مرحله 7: ذخیره مدل آموزش‌دیده"))
            model.save(MODEL_PATH)
            self.events.put(("finished", model, accuracy, loss))

        except Exception as e:
            self.events.put(("error", str(e)))

    # ---------------------------
    # دریافت پیام‌های Thread
    # ---------------------------
    def process_events(self):
        try:
            while True:
                event = self.events.get_nowait()

                if event[0] == "log":
                    self.log(event[1])

                elif event[0] == "finished":
                    self.model = event[1]
                    accuracy = event[2]
                    loss = event[3]

                    self.progress.stop()
                    self.status.config(
                        text="آموزش با موفقیت پایان یافت",
                        fg="green"
                    )
                    self.log("--------------------------------")
                    self.log("آموزش پایان یافت.")
                    self.log(f"Test Accuracy: {accuracy * 100:.2f}%")
                    self.log(f"Test Loss: {loss:.4f}")
                    self.log(f"مدل ذخیره شد: {MODEL_PATH}")

                    self.train_button.config(state="normal")
                    self.predict_button.config(state="normal")
                    messagebox.showinfo(
                        "پایان آموزش",
                        "شبکه عصبی آموزش دید و مدل ذخیره شد."
                    )

                elif event[0] == "error":
                    self.progress.stop()
                    self.status.config(text="خطا در اجرای برنامه", fg="red")
                    self.log("ERROR: " + event[1])
                    self.train_button.config(state="normal")
                    self.predict_button.config(
                        state="normal" if self.model is not None else "disabled"
                    )
                    messagebox.showerror("خطا", event[1])

        except queue.Empty:
            pass

        self.root.after(100, self.process_events)

    # ---------------------------
    # انتخاب تصویر جدید
    # ---------------------------
    def select_image(self):
        path = filedialog.askopenfilename(
            title="انتخاب تصویر عدد دست‌نویس",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp")
            ]
        )
        if not path:
            return

        try:
            self.selected_image = path
            img = Image.open(path).convert("L")
            img.thumbnail((150, 150))
            self.photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=self.photo, text="")
            self.result_label.config(
                text="تصویر انتخاب شد. دکمه تشخیص را بزنید."
            )
        except Exception as e:
            messagebox.showerror("خطا در باز کردن تصویر", str(e))

    # ---------------------------
    # پیش‌بینی عدد
    # ---------------------------
    def predict_digit(self):
        if self.model is None:
            messagebox.showwarning("هشدار", "ابتدا شبکه عصبی را آموزش دهید.")
            return

        if not self.selected_image:
            messagebox.showwarning("هشدار", "ابتدا یک تصویر انتخاب کنید.")
            return

        try:
            x = preprocess_image(self.selected_image)
            prediction = self.model.predict(x, verbose=0)[0]
            digit = int(np.argmax(prediction))
            confidence = float(prediction[digit] * 100)

            self.result_label.config(
                text=(
                    f"عدد تشخیص داده شده: {digit}\n"
                    f"میزان اطمینان شبکه: {confidence:.2f}%"
                ),
                fg="green"
            )
        except Exception as e:
            messagebox.showerror("خطا در تشخیص", str(e))


# -------------------------------
# اجرای برنامه
# -------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognitionApp(root)
    root.mainloop()
