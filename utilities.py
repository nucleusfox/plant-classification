import matplotlib.pyplot as plt
from fastai.vision.core import show_image, show_titled_image

def plot_img(img, label=None, text=None, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    if label:
        title = f"Label: {label}"
        show_titled_image((img, title), ax=ax)
    else:
        show_image(img, ax=ax)

    if text:
        ax.text( 0.5, -0.1, text, transform=ax.transAxes, ha="center", va="top", fontsize=10 )
        ax.xaxis.set_label_position("top")

    if ax is None:
        plt.show()
        
def plot_8_img(imgs_labels):
    fig, axes = plt.subplots(2, 4, figsize=(2*6, 4))
    
    img_iter = iter(imgs_labels)
    for ax in axes.flatten():
        img, label = next(img_iter)
        
        plot_img(img, text=label, ax=ax)
        
    plt.show()

def plot_results(train_losses, train_accs, val_losses, val_accs):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss vs Epoch")
    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label='Train Acc')
    plt.plot(epochs, val_accs, label='Val Acc')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy vs Epoch")
    plt.show()