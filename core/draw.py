import matplotlib.pyplot as plt

def plot_train_history(history, save_path, experiment_name):

    fig, axes = plt.subplots(2, 1)
    epochs = range(len(history["acc"]))

    axes[0].plot(epochs, history["acc"], "r", label="acc")
    axes[0].plot(epochs, history["val_acc"], "b", label="val_acc")
    axes[0].set(xlabel="epochs", ylabel="%")
    axes[0].set_title("Accuracy")


    axes[1].plot(epochs, history["loss"], "r")
    axes[1].plot(epochs, history["val_loss"], "b")
    axes[1].set(xlabel="epochs", ylabel="bit")
    axes[1].set_title("Loss")
    
    fig.suptitle(experiment_name)

    plt.savefig(save_path)
