# -*- coding: utf-8 -*-

# Form implementation generated from reading ui file 'welcomescreen.ui'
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
from PyQt5 import QtWidgets
import FYP_PROJECT
from PyQt5.QtWidgets import QMessageBox
import tkinter as tk
from tkinter import *
from tkinter.filedialog import askopenfilename
import matplotlib.pyplot as plt
import numpy as np
from os import system
import pyqtgraph as pg
from sklearn.metrics import accuracy_score
import pandas as pd
from PyQt5.QtWidgets import QVBoxLayout 
TestPath = None
ECG_Signal, X_train, y_train = [], [], []
X_test, y_test = [], []

class WelcomeScreen(QDialog):
    def __init__(self):
        super(WelcomeScreen, self).__init__()
        loadUi("welcomescreen.ui",self)
        self.bt_login.clicked.connect(self.gotologin)
        self.bt_register.clicked.connect(self.gotoRegister)
        self.setWindowTitle("HeartBeat Biometric System - Welcome Screen")
        

    def gotologin(self):
        login = Authenticate()
        widget.addWidget(login)
        widget.setCurrentIndex(widget.currentIndex()+1)
        

    def gotoRegister(self):
        register = Registration()
        widget.addWidget(register)
        widget.setCurrentIndex(widget.currentIndex() + 1)

class Authenticate(QDialog):
    def __init__(self):
        super(Authenticate, self).__init__()
        loadUi("login.ui",self)
        self.bt_back.clicked.connect(self.gotoback)
        self.bt_upload.clicked.connect(self.SignalBrowsing)
        self.bt_authenticate.clicked.connect(self.authenticate)
        self.graph.setBackground((247, 247, 247))      # RGB each 0-255
        
        
        #self.graph.setStyleSheet(
        #    "background-color: rgb(255, 255, 255);"
        #    "color: rgb(0, 0, 0);"
            
        #)
        # plot data: x, y values
        
    def authenticate(self):
        self.PreProcessing()
        self.FeatureExtraction()
        self.RunGaussianNB()
        
    def gotoback(self):
         ui = WelcomeScreen()
         widget.addWidget(ui)
         widget.setCurrentIndex(widget.currentIndex() + 1)
    
    def SignalBrowsing(self):
        global TestPath
        filename=QFileDialog.getOpenFileName()
        TestPath=filename[0];
        TestPath = TestPath.replace('/','\\')
        self.LoadSignal();


    
    def LoadSignal(self):
        global ECG_Signal, TestPath, X_train, y_train
        ECG_Signal=[]

        
        with open(TestPath) as fileHandle:
            for line in fileHandle:
                line = line.rstrip()
                ECG_Signal.append(float(line))
        self.graph.plot(ECG_Signal)
        x = list(range(len(ECG_Signal)))
        #self.graph=
        #plt.figure()
        #plt.plot(x, ECG_Signal)
        #plt.title('Input ECG Signal')
     
        X_train= np.load('FullX_train.npy')
        y_train= np.load('Fully_train.npy')
        text = TestPath.split('.')[0]
        Labely=int(text[-2:])
        print(Labely)
        
        #plt.show()



    SubSegments = []
    def PreProcessing(self):
        global ECG_Signal, SubSegments
        SubSegments = FYP_PROJECT.PreProcessing(ECG_Signal)
        #plt.show()


    X_test, y_test = [], []
    def FeatureExtraction(self):
        global SubSegments, X_test, y_test
        featureVector = FYP_PROJECT.FeatureExtraction(SubSegments)
         #print (len(featureVector))
        X_test=[]
        y_test = np.array(y_test)
        for i in featureVector:
            X_test.append(i)
            
                 
        #X_test = X_test.reshape(X_test.shape[:2])
        _ = system('cls')
        plt.show()
    def RunGaussianNB(self):
        #_ = system('cls')
        global  X_test, y_test, X_train, y_train
        Classifier = FYP_PROJECT.RunClassifier(X_train, y_train, 'GaussianNB', None, None)
        text = TestPath.split('.')[0]
        Labely=int(text[-2:])
        N = 8
        y_test = np.array([Labely] * N)
        predictions = Classifier.predict(X_test)
        acc = round(accuracy_score(y_test,predictions)*100)
        print ('Accuracy for Person using GaussianNB is: {}%'.format(acc))
        msg = QMessageBox()
        msg.setWindowTitle("Authentication Result")
        if acc > 70:
            msg.setIcon(QMessageBox.Question)
            msg.setText("Authenticated.............!!!!!!!!")
        else:
            msg.setIcon(QMessageBox.Critical)
            msg.setText("Not Authenticated.............!!!!!!!!")
        msg.setStandardButtons(QMessageBox.Ok)    
        x = msg.exec_() 
class Registration(QDialog):
    def __init__(self):
        super(Registration, self).__init__()
        loadUi("Registeration.ui",self)
        self.bt_back.clicked.connect(self.gotoback)
    def gotoback(self):
         ui = WelcomeScreen()
         widget.addWidget(ui)
         widget.setCurrentIndex(widget.currentIndex() + 1)

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    Dialog = QtWidgets.QDialog()
    ui = WelcomeScreen()
    widget = QtWidgets.QStackedWidget()
    widget.addWidget(ui)
    widget.setFixedHeight(800)
    widget.setFixedWidth(1200)
    widget.show()
    sys.exit(app.exec_())

