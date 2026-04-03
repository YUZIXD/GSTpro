import pandas as pd
import matplotlib.pyplot as plt

class TrainResults:
    def __init__(self, loss_records, best_epoch, epochs_trained, total_training_time):
        self.train_losses = loss_records['train_losses']
        self.val_losses = loss_records['val_losses']

        self.reconx_losses = None if len(loss_records['reconx_losses']) == 0 else loss_records['reconx_losses']
        self.cont_losses = None if len(loss_records['cont_losses']) == 0 else loss_records['cont_losses']
        self.simi_losses = None if len(loss_records['simi_losses']) == 0 else loss_records['simi_losses']

        self.best_epoch = best_epoch
        self.epochs_trained = epochs_trained
        self.total_training_time = total_training_time

    def __str__(self):
        # return f"Best val loss: {self.val_losses[self.best_epoch]:.4f}, best r2 val: {self.val_r2s[self.best_epoch]:.4f}, at epoch {self.best_epoch}"
        return f"Best val loss: {self.val_losses[self.best_epoch]:.4f} at epoch {self.best_epoch}"


    def plot(self, show_fig = True, save_path = None):

        # TODO: add vertical line at best epoch

        fig, axes = plt.subplots(figsize=(5, 4))  # Create a subplot with 2 rows

        # Plot the first set of data
        axes.plot(self.train_losses, label='Training Loss')
        axes.plot(self.val_losses, label='Validation Loss')
        if self.reconx_losses is not None:
            axes.plot(self.reconx_losses, label='Recon Feature Loss')
        if self.cont_losses is not None:
            axes.plot(self.cont_losses, label='Contrast Loss')
        if self.simi_losses is not None:
            axes.plot(self.simi_losses, label='Similarity Loss')
        axes.title.set_text(
            "Losses, Best Validation Loss: {:.4f}, at Epoch {}".format(self.val_losses[self.best_epoch], self.best_epoch))

        # add vertical line at best epoch, label it
        axes.axvline(x=self.best_epoch, color='r', linestyle='--', label='Best Epoch')
        #axes[0].text(self.best_epoch, 0.5, 'Best Epoch', rotation=90)

        axes.legend()

        if save_path:
            try:
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved to {save_path}")
            except Exception as e:
                print(f"Error saving figure: {e}")

        if show_fig:
            plt.show()
        else:
            plt.close(fig)

        return fig


    def to_pandas(self):
        return pd.DataFrame({'best_epoch': self.best_epoch + 1, 'epochs_trained': self.epochs_trained,
                             'total_training_time': self.total_training_time,
                             'best_val_loss': self.val_losses[self.best_epoch]}, index=[0]) 