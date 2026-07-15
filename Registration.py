# -*- coding: utf-8 -*-

# Form implementation generated from reading ui file 'Registration.ui'
#
# Created by: PyQt5 UI code generator 5.9.2
#
# WARNING! All changes made in this file will be lost!

import sys
from PyQt5.uic import loadUi
from PyQt5 import QtWidgets
from PyQt5.QtWidgets import QDialog, QApplication, QFileDialog, QWidget
from PyQt5.QtGui import QPixmap
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import QPixmap
from PyQt5 import QtGui, QtCore
from PyQt5.QtGui import QCursor
from PyQt5 import QtCore, QtGui, QtWidgets

class Registration(QDialog):
    def __init__(self):
        super(Registration, self).__init__()
        loadUi("Registeration.ui",self)
        
if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    Dialog = QtWidgets.QDialog()
    ui = Registration()
    widget = QtWidgets.QStackedWidget()
    widget.addWidget(ui)
    widget.setFixedHeight(800)
    widget.setFixedWidth(1200)
    
    widget.show()
    
    sys.exit(app.exec_())