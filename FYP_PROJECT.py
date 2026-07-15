from typing import NamedTuple
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, lfilter
from scipy.fftpack import dct
from joblib import dump, load
import cv2
import os
from math import *
from cmath import *
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from os import system
import pandas as pd



def butter_bandpass(lowcut, highcut, fs, order):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def butter_bandpass_filter(EcgSignal, lowcut = 1, highcut = 40, fs=1000 , order=1):
    b, a = butter_bandpass(lowcut, highcut, fs, order= order)
    EcgFilterdSignal = lfilter(b, a, EcgSignal)
    return EcgFilterdSignal


def DivideSegments(EcgSignal):
    SubSegments = []
    N = len(EcgSignal)
    i = 0
    while(i+820)<N:
        SubSegments.append(EcgSignal[i:i+820])
        i+=820

    return SubSegments


def PreProcessing(EcgSignal):
    x = list(range(len(EcgSignal)))

    EcgSignal = np.array(EcgSignal)
    MeanValue = np.mean(EcgSignal)
    MeanRemoved = EcgSignal - MeanValue
    plt.figure()
    
    plt.plot(x, MeanRemoved)
    plt.title('After Applying Mean Removal on Input ECG Signal')
    plt.xticks([])


    Filterd = butter_bandpass_filter (MeanRemoved)
    plt.figure()
    
    plt.plot(x, Filterd)
    plt.title('Bandpass filter')
    plt.xticks([])


    Normalized = cv2.normalize(Filterd, None, alpha = 0, beta = 1, norm_type = cv2.NORM_MINMAX)
    plt.figure()
    plt.plot(x, Normalized)
    plt.title('Normalized ECG Signal')

    SubSegments = DivideSegments(Normalized)
    plt.figure()
    plt.plot(x[:820], SubSegments[0])
    plt.title('First four heartbeats in ECG Signal, Segmenatation')
    return SubSegments


def DCT(Segment):
    outSignal = []
    N = Segment.size
    for k in range(N):
        s = 0
        for n in range(N):
            s+= (Segment[n]*cos((pi/N)*(n + 0.5)*k).real)
        outSignal.append(s)

    outSignal = np.array(outSignal)
    NonZeroCoeff = [element!=0 for element in outSignal]
    outSignal = outSignal[NonZeroCoeff]
    return outSignal


def AutoCorrelation (Segment):
    N = Segment.size
    tcpy = Segment.copy()
    ComputedNormalized = []
    for i in range(N):
        r11 = np.sum(np.multiply(tcpy,Segment))
        term1 = np.sum(np.power(tcpy,2.0))
        term2 = np.sum(np.power(Segment,2.0))
        p11 = r11/(np.sqrt(term1*term2))
        ComputedNormalized.append(p11)
        firstOne = Segment[0]
        Segment = np.array(list(Segment[1:]) + [firstOne])
    
    return np.array(ComputedNormalized).real


def FeatureExtraction(SubSegments):
    featureVector = []
    for i, Segment in enumerate(SubSegments):
        CorrelatedSignal = AutoCorrelation (Segment)
        DCT_Signal = DCT(CorrelatedSignal)
        if not i:
            x=1
            plt.figure()
            
            plt.plot(range(CorrelatedSignal.size), CorrelatedSignal)
            plt.title('Autocorrelation for the first Segment')
            
            plt.figure()
            plt.plot(range(DCT_Signal.size), DCT_Signal)
            plt.title('DCT_Signal for the first Autocorrelated Segment')
        featureVector.append(DCT_Signal)

    return featureVector
def RunClassifier(x_Train, y_train, classifier, kernel, neighbors):
    Classifer = None
    if classifier=='SVM':
        Classifer = svm.SVC(kernel='rbf',gamma=0.01, coef0=0.1)
    elif classifier=='KNN':
        Classifer = KNeighborsClassifier(n_neighbors=neighbors)
    elif classifier=='GaussianNB':
        Classifer = GaussianNB()
    elif classifier=='BernoulliNB':
        Classifer = BernoulliNB()
    elif classifier=='RandomForest':
        Classifer = RandomForestClassifier(n_jobs=-1)

    Classifer.fit(x_Train, y_train)
    return Classifer

predictions1 ,FullX_test, Fully_test = [], [],[]

        
    
#def Test(TestDirs,Classifer):
    
#    X_test, y_test =[],[]
#    global  FullX_test, Fully_test ,predictions1
#    for test_dir in TestDirs:
#            test_dir = test_dir.replace('/','\\')
#            ECG_Signal=[]
#            with open(test_dir) as fileHandle:
#                for line in fileHandle:
#                    line = line.rstrip()
#                    ECG_Signal.append(float(line))
#            SubSegments = PreProcessing(ECG_Signal)
#            featureVector = FeatureExtraction(SubSegments)
#            #X_test=PreProcessing(ECG_Signal)
#            Label = int (test_dir.split('.')[0][-1])
#            N = len (featureVector)
#            y_test = [Label]*N
#            save(featureVector ,Label)
#            X_test, y_test = np.array(featureVector), np.array(y_test)
#            X_test = X_test.reshape(X_test.shape[:2])
#            FullX_test.append(X_test)
#            Fully_test.append(y_test)

#    #np.save('FullX_test.npy',FullX_test)
#    #np.save('Fully_test.npy',Fully_test)
#    #FullX_test = np.array(FullX_test)
#    #FullX_test= FullX_test.reshape(5,820)
#    #Fully_test = np.array(Fully_test)
    
#    #predictions1 = Classifer.predict(FullX_test)
#    #acc1 = round(accuracy_score(Fully_test,predictions1),4)*100
#    print ('Accuracy  {}%'.format(acc1))
#    #for x_test, y1_test in FullX_test,Fully_test:
#    #    predictions = Classifer.predict(x_test)
#    #    acc = round(accuracy_score(y1_test,predictions)*100)
#    #    print ('Accuracy for Person # {} is: {}%'.format(ik,acc))
#    #    ik+=1
def Test(TestDirs,Classifer):
   FullX_test, Fully_test = [], []
   #for test_dir in TestDirs:
   #      test_dir = test_dir.replace('/','\\')
   #      ECG_Signal=[]

   #      with open(test_dir) as fileHandle:
   #          for line in fileHandle:
   #              line = line.rstrip()
   #              ECG_Signal.append(float(line))
         
   #      SubSegments = PreProcessing(ECG_Signal)
   #      featureVector = FeatureExtraction(SubSegments)
   #      Label = int (test_dir.split('.')[0][-1]) 

   #      N = len (featureVector)
   #      y_test = [Label]* N

   #      X_test, y_test = np.array(featureVector), np.array(y_test)
   #          for i in X_test:
   #              FullX_test.append(i)
   #              Fully_test.append(Label)
   #      for i in X_test:
   #          FullX_test.append(i)
   #          Fully_test.append(Label)

   FullX_test = np.load('FullX_test.npy')
   Fully_test = np.load('Fully_test.npy')

   predictions1 = Classifer.predict(FullX_test)
   acc1 = round(accuracy_score(Fully_test,predictions1),4)*100
   print ('Accuracy  {}%'.format(acc1))
   
     
    #ik = 1
    #for X_test, y_test in zip(FullX_test,Fully_test):
    #    predictions = Classifer.predict(X_test)
    #    acc = round(accuracy_score(y_test,predictions),4)*100
    #    print ('Accuracy for Person # {} is: {}%'.format(ik,acc))
    #    ik+=1
def Train(TestDirs):
    FullX_test, Fully_test = [], []
    if os.path.exists('FullX_test.npy') and os.path.exists('Fully_test.npy'):
        #FullX_test = np.load('FullX_train.npy')
        #Fully_test = np.load('Fully_train.npy')
        for Train_dir in TestDirs:
             Train_dir = Train_dir.replace('/','\\')
             ECG_Signal=[]
             with open(Train_dir) as fileHandle:
                  for line in fileHandle:
                       line = line.rstrip()
                       ECG_Signal.append(float(line))
             SubSegments = PreProcessing(ECG_Signal)
             featureVector = FeatureExtraction(SubSegments)
             text = Train_dir.split('.')[0]
             label=int(text[-2:])
    #         N = len (featureVector)
    #         y_test = [Label]* N
             for i in featureVector:
                  FullX_test.append(i)
                  Fully_test.append(label)

    else:
        for Train_dir in TestDirs:
             Train_dir = Train_dir.replace('/','\\')
             ECG_Signal=[]
             with open(Train_dir) as fileHandle:
                  for line in fileHandle:
                       line = line.rstrip()
                       ECG_Signal.append(float(line))
             SubSegments = PreProcessing(ECG_Signal)
             featureVector = FeatureExtraction(SubSegments)
             text = Train_dir.split('.')[0]
             label=int(text[-2:])
    #         N = len (featureVector)
    #         y_test = [Label]* N
             for i in featureVector:
                  FullX_test.append(i)
                  Fully_test.append(label)

    np.save('FullX_test.npy',FullX_test)
    np.save('Fully_test.npy',Fully_test)
def RunTrain(classifier):
    Classifer = None
    if classifier=='SVM':
        Classifer = svm.SVC()
    elif classifier=='KNN':
        Classifer = KNeighborsClassifier(2)
    elif classifier=='GaussianNB':
        Classifer = GaussianNB()
    elif classifier=='BernoulliNB':
        Classifer = BernoulliNB()
    elif classifier=='RandomForest':
        Classifer = RandomForestClassifier(n_jobs=-1)
    X_train= np.load('FullX_train.npy')
    y_train=np.load('Fully_train.npy')
    Classifer.fit(X_train, y_train)
    return Classifer

TestDirs = [r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test01.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test02.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test03.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test04.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test05.txt',
               r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test06.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test07.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test08.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test09.txt',
               r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test10.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test11.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\test12.txt',
          
              ]
TrianDirs = [ r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train01.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train02.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train03.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train04.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train05.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train06.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train07.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train08.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train09.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train10.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train11.txt',
              r'C:\Users\laptop\Desktop\person-identification-system-based-on-ecg-signals-master\person-identification-system-based-on-ecg-signals-master\testing\train12.txt',
           
              ]
if __name__ == "__main__":
    print('SVM')
    Classifer = RunTrain('SVM')
    #filename = 'SVM.sav'
    #joblib.dump(model, filename)
    Test(TestDirs,Classifer)
    #Train(TestDirs)
    print('done')
    print('')
    #FullX_test = np.load('FullX_test.npy')
    #Fully_test = np.load('Fully_test.npy')
    #x=1
    print('KNN')
    Classifer = RunTrain('KNN')
    Test(TestDirs,Classifer)
    print('done')
    print('')

    print('GaussianNB')
    Classifer = RunTrain('GaussianNB')
    Test(TestDirs,Classifer)
    print('done')
    print('')

    print('BernoulliNB')
    Classifer = RunTrain('BernoulliNB')
    Test(TestDirs,Classifer)
    print('done')
    print('')

    print('RandomForest')
    Classifer = RunTrain('RandomForest')
    Test(TestDirs,Classifer)
    print('done')
    print('')
    