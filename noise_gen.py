import sys
import math
import random
import time
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel, QFormLayout, 
                             QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QSlider,
                             QCheckBox, QApplication, QHBoxLayout, QFileDialog)
from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

# --- NOISE GENERATION ALGORITHMS ---
# All algorithms are implemented in pure Python.

class NoiseGenerator:
    """
    Contains static methods for generating different types of noise.
    Includes a 4D Simplex noise implementation for true seamless FBM.
    """
    
    # --- 4D Simplex Noise for Seamless FBM ---
    perm = []
    grad4 = [
        [0,1,1,1], [0,1,1,-1], [0,1,-1,1], [0,1,-1,-1], [0,-1,1,1], [0,-1,1,-1], [0,-1,-1,1], [0,-1,-1,-1],
        [1,0,1,1], [1,0,1,-1], [1,0,-1,1], [1,0,-1,-1], [-1,0,1,1], [-1,0,1,-1], [-1,0,-1,1], [-1,0,-1,-1],
        [1,1,0,1], [1,1,0,-1], [1,-1,0,1], [1,-1,0,-1], [-1,1,0,1], [-1,1,0,-1], [-1,-1,0,1], [-1,-1,0,-1],
        [1,1,1,0], [1,1,-1,0], [1,-1,1,0], [1,-1,-1,0], [-1,1,1,0], [-1,1,-1,0], [-1,-1,1,0], [-1,-1,-1,0]
    ]
    simplex = [
        [0,1,2,3],[0,1,3,2],[0,0,0,0],[0,2,3,1],[0,0,0,0],[0,0,0,0],[0,0,0,0],[1,2,3,0],
        [0,2,1,3],[0,0,0,0],[0,3,1,2],[0,3,2,1],[0,0,0,0],[0,0,0,0],[0,0,0,0],[1,3,2,0],
        [0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],
        [1,2,0,3],[0,0,0,0],[1,3,0,2],[0,0,0,0],[0,0,0,0],[0,0,0,0],[2,3,0,1],[2,3,1,0],
        [1,0,2,3],[1,0,3,2],[0,0,0,0],[0,0,0,0],[0,0,0,0],[2,0,3,1],[0,0,0,0],[2,1,3,0],
        [0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],
        [2,0,1,3],[0,0,0,0],[0,0,0,0],[0,0,0,0],[3,0,1,2],[3,0,2,1],[0,0,0,0],[3,1,2,0],
        [2,1,0,3],[0,0,0,0],[0,0,0,0],[0,0,0,0],[3,1,0,2],[0,0,0,0],[3,2,0,1],[3,2,1,0]
    ]

    @staticmethod
    def _initialize_simplex(seed):
        if not NoiseGenerator.perm or seed is not None:
            if seed is not None: random.seed(seed)
            p = list(range(256)); random.shuffle(p)
            NoiseGenerator.perm = p + p

    @staticmethod
    def _dot(g, x, y, z, w):
        return g[0]*x + g[1]*y + g[2]*z + g[3]*w

    @staticmethod
    def simplex_noise4d(x, y, z, w):
        NoiseGenerator._initialize_simplex(None)
        F4 = (math.sqrt(5.0) - 1.0) / 4.0; G4 = (5.0 - math.sqrt(5.0)) / 20.0
        s = (x + y + z + w) * F4
        i, j, k, l = math.floor(x+s), math.floor(y+s), math.floor(z+s), math.floor(w+s)
        t = (i + j + k + l) * G4
        X0, Y0, Z0, W0 = x - (i-t), y - (j-t), z - (k-t), w - (l-t)
        c = (1 if X0 > Y0 else 0) | (1 if X0 > Z0 else 0) << 1 | (1 if Y0 > Z0 else 0) << 2 | (1 if X0 > W0 else 0) << 3 | (1 if Y0 > W0 else 0) << 4 | (1 if Z0 > W0 else 0) << 5
        i1,j1,k1,l1 = NoiseGenerator.simplex[c][0], NoiseGenerator.simplex[c][1], NoiseGenerator.simplex[c][2], NoiseGenerator.simplex[c][3]
        i2,j2,k2,l2 = NoiseGenerator.simplex[c+1][0], NoiseGenerator.simplex[c+1][1], NoiseGenerator.simplex[c+1][2], NoiseGenerator.simplex[c+1][3]
        i3,j3,k3,l3 = NoiseGenerator.simplex[c+2][0], NoiseGenerator.simplex[c+2][1], NoiseGenerator.simplex[c+2][2], NoiseGenerator.simplex[c+2][3]
        x1, y1, z1, w1 = X0 - i1 + G4, Y0 - j1 + G4, Z0 - k1 + G4, W0 - l1 + G4
        x2, y2, z2, w2 = X0 - i2 + 2*G4, Y0 - j2 + 2*G4, Z0 - k2 + 2*G4, W0 - l2 + 2*G4
        x3, y3, z3, w3 = X0 - i3 + 3*G4, Y0 - j3 + 3*G4, Z0 - k3 + 3*G4, W0 - l3 + 3*G4
        x4, y4, z4, w4 = X0 - 1 + 4*G4, Y0 - 1 + 4*G4, Z0 - 1 + 4*G4, W0 - 1 + 4*G4
        ii, jj, kk, ll = i&255, j&255, k&255, l&255
        gi0 = NoiseGenerator.perm[ii+NoiseGenerator.perm[jj+NoiseGenerator.perm[kk+NoiseGenerator.perm[ll]]]] % 32
        gi1 = NoiseGenerator.perm[ii+i1+NoiseGenerator.perm[jj+j1+NoiseGenerator.perm[kk+k1+NoiseGenerator.perm[ll+l1]]]] % 32
        gi2 = NoiseGenerator.perm[ii+i2+NoiseGenerator.perm[jj+j2+NoiseGenerator.perm[kk+k2+NoiseGenerator.perm[ll+l2]]]] % 32
        gi3 = NoiseGenerator.perm[ii+i3+NoiseGenerator.perm[jj+j3+NoiseGenerator.perm[kk+k3+NoiseGenerator.perm[ll+l3]]]] % 32
        gi4 = NoiseGenerator.perm[ii+1+NoiseGenerator.perm[jj+1+NoiseGenerator.perm[kk+1+NoiseGenerator.perm[ll+1]]]] % 32
        n = 0
        t0 = 0.6 - X0*X0 - Y0*Y0 - Z0*Z0 - W0*W0;       
        if t0 > 0: n += (t0**4) * NoiseGenerator._dot(NoiseGenerator.grad4[gi0], X0, Y0, Z0, W0)
        t1 = 0.6 - x1*x1 - y1*y1 - z1*z1 - w1*w1;       
        if t1 > 0: n += (t1**4) * NoiseGenerator._dot(NoiseGenerator.grad4[gi1], x1, y1, z1, w1)
        t2 = 0.6 - x2*x2 - y2*y2 - z2*z2 - w2*w2;       
        if t2 > 0: n += (t2**4) * NoiseGenerator._dot(NoiseGenerator.grad4[gi2], x2, y2, z2, w2)
        t3 = 0.6 - x3*x3 - y3*y3 - z3*z3 - w3*w3;       
        if t3 > 0: n += (t3**4) * NoiseGenerator._dot(NoiseGenerator.grad4[gi3], x3, y3, z3, w3)
        t4 = 0.6 - x4*x4 - y4*y4 - z4*z4 - w4*w4;       
        if t4 > 0: n += (t4**4) * NoiseGenerator._dot(NoiseGenerator.grad4[gi4], x4, y4, z4, w4)
        return (n * 27.0 + 1.0) / 2.0

    # --- Cellular Noise ---
    @staticmethod
    def _get_distance(dx, dy, dist_func):
        if dist_func == "Euclidean": return math.sqrt(dx*dx + dy*dy)
        if dist_func == "Manhattan": return abs(dx) + abs(dy)
        if dist_func == "Chebyshev": return max(abs(dx), abs(dy))
        return 0.0

    @staticmethod
    def cellular_noise(x, y, seed, dist_func, return_type, jitter, period_x=0, period_y=0):
        int_x, int_y = math.floor(x), math.floor(y)
        min_dist1, min_dist2 = 1e6, 1e6
        point_at_min_dist = (0,0)
        for i in range(-1, 2):
            for j in range(-1, 2):
                cell_x, cell_y = int_x + i, int_y + j
                if period_x > 0: cell_x = int(cell_x % period_x)
                if period_y > 0: cell_y = int(cell_y % period_y)
                cell_seed = seed + (cell_x * 15485863) + (cell_y * 32452843)
                rand = random.Random(cell_seed)
                point = (cell_x + rand.uniform(0, 1.0) * jitter, cell_y + rand.uniform(0, 1.0) * jitter)
                dx, dy = abs(x - point[0]), abs(y - point[1])
                if period_x > 0 and dx > period_x / 2: dx = period_x - dx
                if period_y > 0 and dy > period_y / 2: dy = period_y - dy
                dist = NoiseGenerator._get_distance(dx, dy, dist_func)
                if dist < min_dist1: min_dist2, min_dist1, point_at_min_dist = min_dist1, dist, point
                elif dist < min_dist2: min_dist2 = dist
        if return_type == "Distance": return min(min_dist1, 1.0)
        if return_type == "Distance2": return min(min_dist2, 1.0)
        if return_type == "CellValue":
            px, py = math.floor(point_at_min_dist[0]), math.floor(point_at_min_dist[1])
            cell_seed = seed + (px * 15485863) + (py * 32452843)
            return random.Random(cell_seed).random()
        return 0.0

    @staticmethod
    def fbm_cellular_noise(x, y, seed, octaves, lacunarity, gain, dist_func, return_type, jitter, period_x=0, period_y=0):
        total, frequency, amplitude, max_value = 0.0, 1.0, 1.0, 0.0
        for i in range(octaves):
            px = period_x * frequency if period_x > 0 else 0
            py = period_y * frequency if period_y > 0 else 0
            total += NoiseGenerator.cellular_noise(x * frequency, y * frequency, seed + i, dist_func, return_type, jitter, px, py) * amplitude
            max_value += amplitude
            amplitude *= gain
            frequency *= lacunarity
        return total / max_value if max_value > 0 else 0.0

# --- THREADED WORKER FOR NOISE GENERATION ---

class NoiseWorker(QObject):
    finished = pyqtSignal(QImage, float)

    def generate(self, params, width, height):
        start_time = time.time()
        noise_map = [[0.0] * width for _ in range(height)]
        period_x = int(width) if params["seamless"] else 0
        period_y = int(height) if params["seamless"] else 0
        fbm_args = {"seed": params["seed"], "octaves": params["octaves"], "lacunarity": params["lacunarity"], "gain": params["gain"]}
        cellular_args = {"dist_func": params["dist_func"], "return_type": params["return_type"], "jitter": params["jitter"]}
        if params["noise_type"] == "FBM (Perlin)":
            NoiseGenerator._initialize_simplex(fbm_args["seed"])

        for y in range(height):
            for x in range(width):
                if params["noise_type"] == "FBM (Perlin)":
                    total, octave_freq, amplitude, max_value = 0.0, 1.0, 1.0, 0.0
                    for _ in range(fbm_args["octaves"]):
                        if params["seamless"]:
                            angle_x = 2 * math.pi * (x / period_x); angle_y = 2 * math.pi * (y / period_y)
                            combined_freq = params["frequency"] * octave_freq
                            nx = math.cos(angle_x) * combined_freq; ny = math.sin(angle_x) * combined_freq
                            nz = math.cos(angle_y) * combined_freq; nw = math.sin(angle_y) * combined_freq
                            noise_val = NoiseGenerator.simplex_noise4d(nx, ny, nz, nw)
                        else: # Non-seamless
                            nx = x * params["frequency"] * octave_freq; ny = y * params["frequency"] * octave_freq
                            noise_val = NoiseGenerator.simplex_noise4d(nx, ny, 0, 0)
                        total += noise_val * amplitude
                        max_value += amplitude
                        amplitude *= fbm_args["gain"]
                        octave_freq *= fbm_args["lacunarity"]
                    noise_map[y][x] = total / max_value if max_value > 0 else 0.0
                elif params["noise_type"] == "Cellular":
                    px = period_x * params["frequency"] if period_x > 0 else 0
                    py = period_y * params["frequency"] if period_y > 0 else 0
                    noise_map[y][x] = NoiseGenerator.fbm_cellular_noise(x * params["frequency"], y * params["frequency"], period_x=px, period_y=py, **fbm_args, **cellular_args)

        image = QImage(width, height, QImage.Format_Grayscale8)
        for y in range(height):
            for x in range(width):
                color = int(max(0, min(255, noise_map[y][x] * 255)))
                rgb = (color << 16) | (color << 8) | color
                image.setPixel(x, y, rgb)
        self.finished.emit(image, time.time() - start_time)

# --- STANDALONE PYQT APPLICATION ---

class NoiseGeneratorApp(QMainWindow):
    start_generation = pyqtSignal(dict, int, int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Standalone Noise Generator")
        self.setGeometry(100, 100, 400, 600)
        
        self.save_path = ""
        
        mainWidget = QWidget()
        self.setCentralWidget(mainWidget)
        layout = QVBoxLayout()
        mainWidget.setLayout(layout)
        
        self.preview_label = QLabel("Click a control to generate preview")
        self.preview_label.setMinimumSize(256, 256); self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("border: 1px solid gray;"); layout.addWidget(self.preview_label)

        controls_layout = QFormLayout()
        self.noise_type_combo = QComboBox(); self.noise_type_combo.addItems(["FBM (Perlin)", "Cellular"])
        self.seed_spinbox = QSpinBox(); self.seed_spinbox.setRange(0, 99999)
        self.freq_slider = QSlider(Qt.Horizontal); self.freq_slider.setRange(1, 400); self.freq_slider.setValue(20)
        self.freq_label = QLabel(f"{self.freq_slider.value() / 1000.0:.3f}")
        freq_layout = QHBoxLayout(); freq_layout.addWidget(self.freq_slider); freq_layout.addWidget(self.freq_label)
        self.seamless_checkbox = QCheckBox("Seamless")
        controls_layout.addRow("Noise Type:", self.noise_type_combo); controls_layout.addRow("Seed:", self.seed_spinbox)
        controls_layout.addRow("Frequency:", freq_layout); controls_layout.addRow("", self.seamless_checkbox)
        layout.addLayout(controls_layout)

        self.fractal_group = QGroupBox("Fractal")
        fractal_layout = QFormLayout()
        self.octaves_spinbox = QSpinBox(); self.octaves_spinbox.setRange(1, 16); self.octaves_spinbox.setValue(5)
        self.lacunarity_spinbox = QDoubleSpinBox(); self.lacunarity_spinbox.setRange(0.1, 4.0); self.lacunarity_spinbox.setSingleStep(0.1); self.lacunarity_spinbox.setValue(2.0)
        self.gain_spinbox = QDoubleSpinBox(); self.gain_spinbox.setRange(0.0, 1.0); self.gain_spinbox.setSingleStep(0.1); self.gain_spinbox.setValue(0.5)
        fractal_layout.addRow("Octaves:", self.octaves_spinbox); fractal_layout.addRow("Lacunarity:", self.lacunarity_spinbox)
        fractal_layout.addRow("Gain:", self.gain_spinbox); self.fractal_group.setLayout(fractal_layout)
        layout.addWidget(self.fractal_group)

        self.cellular_group = QGroupBox("Cellular")
        cellular_layout = QFormLayout()
        self.distance_func_combo = QComboBox(); self.distance_func_combo.addItems(["Euclidean", "Manhattan", "Chebyshev"])
        self.return_type_combo = QComboBox(); self.return_type_combo.addItems(["Distance", "Distance2", "CellValue"])
        self.jitter_spinbox = QDoubleSpinBox(); self.jitter_spinbox.setRange(0.0, 2.0); self.jitter_spinbox.setSingleStep(0.1); self.jitter_spinbox.setValue(1.0)
        cellular_layout.addRow("Distance Function:", self.distance_func_combo); cellular_layout.addRow("Return Type:", self.return_type_combo)
        cellular_layout.addRow("Jitter:", self.jitter_spinbox); self.cellular_group.setLayout(cellular_layout)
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
        
        self.controls = [self.noise_type_combo, self.seed_spinbox, self.freq_slider, self.seamless_checkbox, self.octaves_spinbox, self.lacunarity_spinbox,
                         self.gain_spinbox, self.distance_func_combo, self.return_type_combo, self.jitter_spinbox, self.save_button,
                         self.width_spinbox, self.height_spinbox]

        self.thread = QThread(); self.worker = NoiseWorker(); self.worker.moveToThread(self.thread)
        self.start_generation.connect(self.worker.generate); self.worker.finished.connect(self.on_generation_finished)
        self.thread.start()

        self.noise_type_combo.currentTextChanged.connect(self.request_preview_update); self.seed_spinbox.valueChanged.connect(self.request_preview_update)
        self.freq_slider.valueChanged.connect(self.update_freq_label); self.freq_slider.sliderReleased.connect(self.request_preview_update)
        self.seamless_checkbox.stateChanged.connect(self.request_preview_update)
        all_spin_boxes = [self.octaves_spinbox, self.lacunarity_spinbox, self.gain_spinbox, self.jitter_spinbox]
        for control in all_spin_boxes: control.valueChanged.connect(self.request_preview_update)
        all_combos = [self.distance_func_combo, self.return_type_combo]
        for control in all_combos: control.currentTextChanged.connect(self.request_preview_update)
        self.save_button.clicked.connect(self.save_image)

        self.request_preview_update()

    def closeEvent(self, event):
        self.thread.quit()
        self.thread.wait()
        super().closeEvent(event)

    def get_params(self):
        return {"noise_type": self.noise_type_combo.currentText(), "seed": self.seed_spinbox.value(), "frequency": self.freq_slider.value() / 1000.0,
                "seamless": self.seamless_checkbox.isChecked(), "octaves": self.octaves_spinbox.value(), "lacunarity": self.lacunarity_spinbox.value(),
                "gain": self.gain_spinbox.value(), "dist_func": self.distance_func_combo.currentText(), "return_type": self.return_type_combo.currentText(),
                "jitter": self.jitter_spinbox.value()}

    def set_controls_enabled(self, enabled):
        for control in self.controls: control.setEnabled(enabled)

    def update_freq_label(self, value):
        self.freq_label.setText(f"{value / 1000.0:.3f}")

    def request_preview_update(self):
        self.cellular_group.setVisible(self.noise_type_combo.currentText() == "Cellular")
        self.set_controls_enabled(False)
        self.status_label.setText("Generating preview...")
        self.start_generation.emit(self.get_params(), 256, 256)

    def save_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Image", "", "PNG Images (*.png);;JPG Images (*.jpg);;All Files (*)")
        if not path: return
        self.save_path = path
        self.set_controls_enabled(False)
        self.status_label.setText("Generating full-size image...")
        width = self.width_spinbox.value()
        height = self.height_spinbox.value()
        self.start_generation.emit(self.get_params(), width, height)

    def on_generation_finished(self, image, duration):
        if image.width() == 256 and image.height() == 256: # It's a preview
            self.preview_label.setPixmap(QPixmap.fromImage(image))
            self.status_label.setText(f"Preview updated in {duration:.2f}s")
        else: # It's for saving
            image.save(self.save_path)
            self.status_label.setText(f"Image saved to {self.save_path} in {duration:.2f}s")
            self.save_path = ""
        self.set_controls_enabled(True)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = NoiseGeneratorApp()
    window.show()
    sys.exit(app.exec_())
