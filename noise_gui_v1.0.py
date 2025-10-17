import sys
import math
import random
import time
import numpy as np
import noise
from scipy.spatial import cKDTree
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel, QFormLayout, 
                             QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QSlider,
                             QCheckBox, QApplication, QHBoxLayout, QFileDialog)
from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

# --- THREADED WORKER FOR NOISE GENERATION (USING LIBRARIES) ---

class NoiseWorker(QObject):
    finished = pyqtSignal(QImage, float)

    # --- Custom Value Noise Implementation ---
    def _value_noise2D(self, x, y, seed=0, **kwargs):
        """
        Generates a 2D Value Noise value for a given coordinate.
        'kwargs' is used to accept unused parameters from the caller.
        """
        # Integer coordinates of the corners of the grid cell
        ix, iy = int(x), int(y)
        
        # Fractional part of the coordinates
        fx, fy = x - ix, y - iy

        # Simple hashing function to get pseudo-random values for the corners
        def get_rand(at_x, at_y):
            # Use a large prime number mix to create a hash
            hash_val = (at_x * 1619 + at_y * 31337 + seed * 52591) & 0x7fffffff
            # Use a seeded random generator for a consistent float
            return random.Random(hash_val).uniform(-1.0, 1.0)

        # Get random values at the four corners
        c00 = get_rand(ix, iy)
        c10 = get_rand(ix + 1, iy)
        c01 = get_rand(ix, iy + 1)
        c11 = get_rand(ix + 1, iy + 1)
        
        # Smooth interpolation
        u = 6 * fx**5 - 15 * fx**4 + 10 * fx**3
        v = 6 * fy**5 - 15 * fy**4 + 10 * fy**3
        
        # Interpolate along x-axis
        lerp_x1 = c00 * (1 - u) + c10 * u
        lerp_x2 = c01 * (1 - u) + c11 * u
        
        # Interpolate along y-axis
        return lerp_x1 * (1 - v) + lerp_x2 * v

    def generate(self, params, width, height):
        start_time = time.time()

        noise_type = params["noise_type"]
        if "Perlin" in noise_type:
            noise_map = self._generate_fbm_gradient(params, width, height, noise.pnoise2)
        elif "Simplex" in noise_type:
            noise_map = self._generate_fbm_gradient(params, width, height, noise.snoise2)
        elif "Value" in noise_type:
            noise_map = self._generate_fbm_gradient(params, width, height, self._value_noise2D)
        elif "Cellular" in noise_type:
            noise_map = self._generate_fbm_cellular(params, width, height)
        
        # Normalize final map to [0, 255] for image conversion
        if np.any(noise_map): # Avoid division by zero on black images
             min_val, max_val = np.min(noise_map), np.max(noise_map)
             if min_val != max_val:
                noise_map = 255 * (noise_map - min_val) / (max_val - min_val)
             else: # Handle flat color
                noise_map.fill(128)
        
        noise_map = noise_map.astype(np.uint8)

        # Create QImage from numpy array
        image = QImage(noise_map.data, width, height, width, QImage.Format_Grayscale8)
        # We need to copy the image data because the numpy array will be garbage collected
        self.finished.emit(image.copy(), time.time() - start_time)

    def _generate_fbm_gradient(self, params, width, height, noise_func):
        # --- FIX: Reverted to pixel-by-pixel loop to fix TypeError ---
        noise_map = np.zeros((height, width))
        
        def fade(t): return 6 * t**5 - 15 * t**4 + 10 * t**3

        for y in range(height):
            for x in range(width):
                total, amplitude, max_value = 0.0, 1.0, 0.0
                octave_frequency = 1.0
                for _ in range(params["octaves"]):
                    scale = params["frequency"] * octave_frequency
                    if params["seamless"]:
                        s, t = x / width, y / height
                        blend_s, blend_t = fade(s), fade(t)
                        n1 = noise_func(x * scale, y * scale, base=params["seed"], octaves=1)
                        n2 = noise_func((x - width) * scale, y * scale, base=params["seed"], octaves=1)
                        n3 = noise_func(x * scale, (y - height) * scale, base=params["seed"], octaves=1)
                        n4 = noise_func((x - width) * scale, (y - height) * scale, base=params["seed"], octaves=1)
                        h_blend1 = n1 * (1 - blend_s) + n2 * blend_s
                        h_blend2 = n3 * (1 - blend_s) + n4 * blend_s
                        noise_val = h_blend1 * (1 - blend_t) + h_blend2 * blend_t
                    else:
                        noise_val = noise_func(x * scale, y * scale, base=params["seed"], octaves=1)
                    total += noise_val * amplitude
                    max_value += amplitude
                    octave_frequency *= params["lacunarity"]
                    amplitude *= params["gain"]
                noise_map[y, x] = total / max_value if max_value > 0 else 0
        return noise_map

    def _generate_fbm_cellular(self, params, width, height):
        total = np.zeros((height, width))
        amplitude = 1.0
        octave_frequency = 1.0
        max_value = 0.0

        for i in range(params["octaves"]):
            combined_frequency = params["frequency"] * octave_frequency
            octave_noise = self._single_cellular_octave(params, width, height, combined_frequency, i)
            
            min_val, max_val = np.min(octave_noise), np.max(octave_noise)
            if max_val != min_val:
                octave_noise = (octave_noise - min_val) / (max_val - min_val)

            total += octave_noise * amplitude
            max_value += amplitude
            amplitude *= params["gain"]
            octave_frequency *= params["lacunarity"]
        
        return total / max_value if max_value > 0 else total

    def _single_cellular_octave(self, params, width, height, frequency, octave_seed):
        random.seed(params["seed"] + octave_seed)
        num_points = max(10, int(width * height * 0.02 * frequency))
        points = np.random.rand(num_points, 2)
        if params["seamless"]:
            points = np.vstack([points + np.array([i, j]) for i in range(-1, 2) for j in range(-1, 2)])

        x = np.linspace(0, 1, width); y = np.linspace(0, 1, height)
        xx, yy = np.meshgrid(x, y)
        positions = np.c_[xx.ravel(), yy.ravel()]
        
        tree = cKDTree(points); distances, indices = tree.query(positions, k=2)
        d1, d2 = distances[:, 0], distances[:, 1]
        
        return_type = params["return_type"]
        if return_type == "Distance": result = d1
        elif return_type == "Distance2": result = d2
        elif return_type == "Distance2Add": result = d1 + d2
        elif return_type == "Distance2Sub": result = d1 - d2
        elif return_type == "Distance2Mul": result = d1 * d2
        elif return_type == "Distance2Div": result = d1 / (d2 + 1e-9) # Avoid division by zero
        elif return_type == "CellValue":
            unique_indices, return_indices = np.unique(indices[:, 0], return_inverse=True)
            rand_gen = np.random.RandomState(params["seed"] + octave_seed)
            point_values = {idx: rand_gen.rand() for idx in unique_indices}
            result = np.array([point_values.get(i) for i in unique_indices])[return_indices]
        
        return result.reshape((height, width))

# --- STANDALONE PYQT APPLICATION ---

class NoiseGeneratorApp(QMainWindow):
    start_generation = pyqtSignal(dict, int, int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Standalone Noise Generator")
        self.setGeometry(100, 100, 400, 600)
        self.save_path = ""
        
        mainWidget = QWidget(); self.setCentralWidget(mainWidget)
        layout = QVBoxLayout(); mainWidget.setLayout(layout)
        
        self.preview_label = QLabel("Click a control to generate preview")
        self.preview_label.setMinimumSize(256, 256); self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("border: 1px solid gray;"); layout.addWidget(self.preview_label)

        controls_layout = QFormLayout()
        self.noise_type_combo = QComboBox()
        # FIX: Re-added "Value" noise
        self.noise_type_combo.addItems(["Perlin", "Simplex", "Value", "Cellular"])
        self.seed_spinbox = QSpinBox(); self.seed_spinbox.setRange(0, 99999)
        self.freq_slider = QSlider(Qt.Horizontal); self.freq_slider.setRange(1, 400); self.freq_slider.setValue(20)
        self.freq_label = QLabel(f"{self.freq_slider.value() / 100.0:.2f}")
        freq_layout = QHBoxLayout(); freq_layout.addWidget(self.freq_slider); freq_layout.addWidget(self.freq_label)
        self.seamless_checkbox = QCheckBox("Seamless")
        controls_layout.addRow("Noise Type:", self.noise_type_combo); controls_layout.addRow("Seed:", self.seed_spinbox)
        controls_layout.addRow("Frequency:", freq_layout); controls_layout.addRow("", self.seamless_checkbox)
        layout.addLayout(controls_layout)

        self.fractal_group = QGroupBox("Fractal")
        fractal_layout = QFormLayout()
        self.octaves_spinbox = QSpinBox(); self.octaves_spinbox.setRange(1, 16); self.octaves_spinbox.setValue(5)
        self.lacunarity_spinbox = QDoubleSpinBox(); self.lacunarity_spinbox.setRange(0.1, 4.0); self.lacunarity_spinbox.setSingleStep(0.1); self.lacunarity_spinbox.setValue(2.0)
        self.gain_spinbox = QDoubleSpinBox(); self.gain_spinbox.setRange(0.0, 2.0); self.gain_spinbox.setSingleStep(0.1); self.gain_spinbox.setValue(0.5)
        fractal_layout.addRow("Octaves:", self.octaves_spinbox); fractal_layout.addRow("Lacunarity:", self.lacunarity_spinbox)
        fractal_layout.addRow("Gain:", self.gain_spinbox); self.fractal_group.setLayout(fractal_layout)
        layout.addWidget(self.fractal_group)

        self.cellular_group = QGroupBox("Cellular")
        cellular_layout = QFormLayout()
        self.return_type_combo = QComboBox()
        self.return_type_combo.addItems(["Distance", "Distance2", "Distance2Add", "Distance2Sub", "Distance2Mul", "Distance2Div", "CellValue"])
        cellular_layout.addRow("Return Type:", self.return_type_combo)
        self.cellular_group.setLayout(cellular_layout)
        layout.addWidget(self.cellular_group); self.cellular_group.hide()
        
        export_size_group = QGroupBox("Export Size")
        export_layout = QHBoxLayout()
        self.width_spinbox = QSpinBox(); self.width_spinbox.setRange(1, 8192); self.width_spinbox.setValue(512)
        self.height_spinbox = QSpinBox(); self.height_spinbox.setRange(1, 8192); self.height_spinbox.setValue(512)
        export_layout.addWidget(QLabel("Width:")); export_layout.addWidget(self.width_spinbox)
        export_layout.addWidget(QLabel("Height:")); export_layout.addWidget(self.height_spinbox)
        export_size_group.setLayout(export_layout)
        layout.addWidget(export_size_group)

        self.save_button = QPushButton("Save Image...")
        self.status_label = QLabel("Ready."); layout.addWidget(self.save_button)
        layout.addWidget(self.status_label); layout.addStretch()
        
        self.controls = [self.noise_type_combo, self.seed_spinbox, self.freq_slider, self.seamless_checkbox, self.octaves_spinbox,
                         self.lacunarity_spinbox, self.gain_spinbox, self.return_type_combo, self.save_button, self.width_spinbox, self.height_spinbox]

        self.thread = QThread(); self.worker = NoiseWorker(); self.worker.moveToThread(self.thread)
        self.start_generation.connect(self.worker.generate); self.worker.finished.connect(self.on_generation_finished)
        self.thread.start()

        self.noise_type_combo.currentTextChanged.connect(self.request_preview_update); self.seed_spinbox.valueChanged.connect(self.request_preview_update)
        self.seamless_checkbox.stateChanged.connect(self.request_preview_update); self.octaves_spinbox.valueChanged.connect(self.request_preview_update)
        self.lacunarity_spinbox.valueChanged.connect(self.request_preview_update); self.gain_spinbox.valueChanged.connect(self.request_preview_update)
        self.return_type_combo.currentTextChanged.connect(self.request_preview_update)
        self.freq_slider.valueChanged.connect(self.update_freq_label); self.freq_slider.sliderReleased.connect(self.request_preview_update)
        self.save_button.clicked.connect(self.save_image)
        self.request_preview_update()

    def closeEvent(self, event):
        self.thread.quit(); self.thread.wait(); super().closeEvent(event)

    def get_params(self):
        return {"noise_type": self.noise_type_combo.currentText(), "seed": self.seed_spinbox.value(), "frequency": self.freq_slider.value() / 100.0,
                "seamless": self.seamless_checkbox.isChecked(), "octaves": self.octaves_spinbox.value(), "lacunarity": self.lacunarity_spinbox.value(),
                "gain": self.gain_spinbox.value(), "return_type": self.return_type_combo.currentText()}

    def set_controls_enabled(self, enabled):
        for control in self.controls: control.setEnabled(enabled)

    def update_freq_label(self, value):
        self.freq_label.setText(f"{value / 100.0:.2f}")

    def request_preview_update(self):
        is_cellular = self.noise_type_combo.currentText() == "Cellular"
        self.cellular_group.setVisible(is_cellular)
        self.fractal_group.setVisible(True)
        self.set_controls_enabled(False)
        self.status_label.setText("Generating preview...")
        self.start_generation.emit(self.get_params(), 256, 256)

    def save_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Image", "", "PNG Images (*.png);;JPG Images (*.jpg);;All Files (*)")
        if not path: return
        self.save_path = path
        self.set_controls_enabled(False)
        self.status_label.setText("Generating full-size image...")
        self.start_generation.emit(self.get_params(), self.width_spinbox.value(), self.height_spinbox.value())

    def on_generation_finished(self, image, duration):
        is_preview = image.width() == 256 and image.height() == 256
        if is_preview:
            self.preview_label.setPixmap(QPixmap.fromImage(image))
            self.status_label.setText(f"Preview updated in {duration:.3f}s")
        else:
            image.save(self.save_path)
            self.status_label.setText(f"Image saved to {self.save_path} in {duration:.2f}s")
            self.save_path = ""
        self.set_controls_enabled(True)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = NoiseGeneratorApp()
    window.show()
    sys.exit(app.exec_())

