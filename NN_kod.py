import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
from keras.models import load_model
from tensorflow import keras
from sklearn.metrics import roc_curve
from sklearn.metrics import auc





def train():
    adat = np.loadtxt('adat_1012_2_szurt2.csv', delimiter=',',skiprows=1,usecols=range(1,11))
    input = adat[:, 0:-1]
    output = adat[:, -1]


    # neur halo model
    model = Sequential()
    model.add(Dense(512, input_dim=adat.shape[1]-1, activation='relu'))
    model.add(Dense(256, activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))


    checkpoint = ModelCheckpoint('model1012_2863.h5', verbose=1, monitor='val_loss',save_best_only=True, mode='auto')

    # compile
    opt = keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'],)

    # trening

    #best weights mentes
    #model.fit(X, y, epochs=15, validation_split=0.4, callbacks=[checkpoint], verbose=False)

    #sima
    #model.fit(input_train, output_train, epochs=200, batch_size=10)

    #plottolashoz
    history = model.fit(input, output, validation_split=0.33, epochs=200, batch_size=10, verbose=0, callbacks=[checkpoint])

    print(history.history.keys())

    # history for accuracy
    plt.figure(1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()
    # history for loss
    plt.figure(2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()


# evaluate
    _, accuracy = model.evaluate(input, output)
    print('Accuracy: %.2f' % (accuracy*100))


def load():

    # load the dataset
    dataset = np.loadtxt('adat_1012_2_szurt.csv', skiprows=1, delimiter=',',usecols=range(1,11))
    # print(dataset)
    # split into input (X) and output (y) variables
    # X = dataset[:,1:10]
    # y = dataset[:,10]
    X = dataset[:,0:9]
    #print(X)
    y = dataset[:,9]
    # print(y)

    X_test=X[0:136]
    y_test=y[0:136]

    #load model
    keras_model = load_model('model1012_286_87.h5')
    keras_model.summary()
    #
    score, acc = keras_model.evaluate(X_test, y_test, batch_size=10)
    #
    print("ACCURCY=")
    print(acc)
    #
    y_pred_keras = keras_model.predict(X_test).ravel()
    fpr_keras, tpr_keras, thresholds_keras = roc_curve(y_test, y_pred_keras)
    auc_keras = auc(fpr_keras, tpr_keras)
    print("AUC=")
    print(auc_keras)
    #
    #
    #prhat = X_test[:,8]
    #test = np.stack((prhat, y_test), axis=-1)
    test = np.stack((y_pred_keras, y_test), axis=-1)
    test2 = test[np.argsort(test[:, 0])]
    true = []
    false = []

    for i in range(test2.shape[0]):
        if test2[i,1]==1:
                   true.append(test2[i,0])
        else:
                   false.append(test2[i,0])

            
    plt.figure(3)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.plot(fpr_keras, tpr_keras, label='Keras (area = {:.3f})'.format(auc_keras))
    #plt.plot(fpr_rf, tpr_rf, label='RF (area = {:.3f})'.format(auc_rf))
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('ROC curve')
    plt.legend(loc='best')
    plt.grid()
    #plt.savefig("img1.png")
    plt.show()

    
    plt.figure(4)
    plt.plot(true,color='r',marker='o',linestyle='none')
    plt.plot(false, color='k',marker='o',linestyle='none')
    plt.grid()
    plt.ylabel('Probabilities')
    plt.xlabel('Index')
    #plt.savefig("y.png")
    plt.show()
    


def main():
 
 #train()
 load()

if __name__ == "__main__":
    main()