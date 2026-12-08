"""Dark JUCE-inspired Photon stylesheet and palette."""

DARK_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #15171c;
    color: #e6e8ec;
    font-family: "Segoe UI", "Roboto", sans-serif;
    font-size: 12px;
}

QFrame#TopNavBar, QFrame#TransportBar {
    background-color: #1b1e24;
    border: 1px solid #2a2e38;
}

QFrame#SidePanel {
    background-color: #181b21;
    border-right: 1px solid #2a2e38;
}

QPushButton {
    background-color: #252932;
    color: #e6e8ec;
    border: 1px solid #353a46;
    border-radius: 6px;
    padding: 5px 12px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2f3440;
    border-color: #4b5263;
}

QPushButton:pressed {
    background-color: #1f222a;
}

QPushButton:checked {
    background-color: #5098e8;
    color: #ffffff;
    border-color: #6aa9ef;
}

QPushButton#PrimaryBtn {
    background-color: #5098e8;
    color: #ffffff;
    border: 1px solid #6aa9ef;
    font-weight: 600;
}

QPushButton#PrimaryBtn:hover {
    background-color: #62a5ef;
}

QPushButton#PillBtn {
    border-radius: 11px;
    padding: 2px 9px;
    font-size: 11px;
}

QComboBox {
    background-color: #22262e;
    color: #e6e8ec;
    border: 1px solid #353a46;
    border-radius: 6px;
    padding: 4px 10px;
    min-height: 22px;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #1e2128;
    color: #e6e8ec;
    selection-background-color: #5098e8;
    border: 1px solid #353a46;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #2b303a;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #5098e8;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #e6e8ec;
    border: 1px solid #5098e8;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}

QProgressBar {
    background-color: #22262e;
    border: 1px solid #353a46;
    border-radius: 5px;
    text-align: center;
    color: #e6e8ec;
    height: 14px;
}

QProgressBar::chunk {
    background-color: #5098e8;
    border-radius: 4px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #4b5263;
    background: #22262e;
}

QCheckBox::indicator:checked {
    background: #5098e8;
    border-color: #6aa9ef;
}

QLabel#MonoTime {
    font-family: "Consolas", "Roboto Mono", monospace;
    font-size: 13px;
    color: #cfd5e0;
}
"""
