import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

epsilon = 1e-10

def enable_dropout(model):
    """Function to enable dropout layers during test-time."""
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

def ekl(model, data_loader, num, bnn):
    model.eval().to(device) # Setting model to evaluation mode
    if not bnn:
        enable_dropout(model)  # Enable dropout for MC Dropout evaluation

    # Helper function to predict using MC Dropout
    def predict(dataloader):
        softmax_list = []
        for inputs, _ in dataloader:
            inputs = inputs.to(device)
            # You can add `.to(device)` if your model is on GPU
            outputs = model(inputs)
            softmax_output = F.softmax(outputs, dim=1)
            softmax_list.append(softmax_output.detach())

        return torch.cat(softmax_list, dim=0).cpu().numpy()

    # Monte Carlo predictions
    preds_mc = [predict(data_loader) for _ in tqdm(range(num))]
    monte_carlo_predictions = np.array(preds_mc)

    # expected_prediction = np.mean(softmax_probs_samples, axis=0)
    # kl_divergences = np.sum(softmax_probs_samples * (np.log(softmax_probs_samples + epsilon) - np.log(expected_prediction + epsilon)), axis=-1)
    # average_kl_divergence = np.mean(kl_divergences, axis=0)
    #
    # print("Average KL Divergence:", average_kl_divergence)
    # return average_kl_divergence
    softmax_probs_samples = np.exp(monte_carlo_predictions) / np.sum(np.exp(monte_carlo_predictions), axis=-1,
                                                                     keepdims=True)

    # Calculate the softmax probabilities for the expected prediction (average prediction)
    expected_prediction = np.mean(softmax_probs_samples, axis=0)

    # Compute the Kullback-Leibler divergence for each sample
    kl_divergences = np.sum(softmax_probs_samples * np.log(softmax_probs_samples / expected_prediction), axis=-1)

    # Average the Kullback-Leibler divergences over all the samples to obtain the average KL divergence
    average_kl_divergence = np.mean(kl_divergences, axis=0)

    # print("Average KL Divergence:", average_kl_divergence)
    return average_kl_divergence



def mi(model, data_loader, num, bnn):
    model.eval().to(device)  # Setting model to evaluation mode
    if not bnn:
        enable_dropout(model)  # Enable dropout for MC Dropout evaluation

    # Helper function to predict using MC Dropout
    def predict(data_loader):
        softmax_list = []
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            # You can add `.to(device)` if your model is on GPU
            outputs = model(inputs)
            softmax_output = F.softmax(outputs, dim=1)
            softmax_list.append(softmax_output.detach())

        return torch.cat(softmax_list, dim=0).cpu().numpy()

    # Monte Carlo predictions
    preds_mc = [predict(data_loader) for _ in tqdm(range(num))]
    monte_carlo_predictions = np.array(preds_mc)
    # Calculate the softmax probabilities for each Monte Carlo Dropout prediction sample
    softmax_probs_samples = np.exp(monte_carlo_predictions) / np.sum(np.exp(monte_carlo_predictions), axis=-1,
                                                                     keepdims=True)

    # Calculate the entropy for each prediction sample
    entropies_samples = -np.sum(softmax_probs_samples * np.log(softmax_probs_samples), axis=-1)

    # Calculate the expected entropy by averaging the entropies over the samples
    expected_entropy = np.mean(entropies_samples, axis=0)

    # Calculate the entropy of the averaged prediction (pˆ)
    average_prediction = np.mean(softmax_probs_samples, axis=0)
    entropy_p_hat = -np.sum(average_prediction * np.log(average_prediction), axis=1)

    # Calculate the mutual information MI(θ, y|x, D)
    mutual_information = entropy_p_hat - expected_entropy

    # print("Mutual Information (MI):", mutual_information)

    return mutual_information


def pv(model, data_loader, num, bnn):
    model.eval().to(device)  # Setting model to evaluation mode
    if not bnn:
        enable_dropout(model)  # Enable dropout for MC Dropout evaluation

    # Helper function to predict using MC Dropout
    def predict(data_loader):
        softmax_list = []
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            # You can add `.to(device)` if your model is on GPU
            outputs = model(inputs)
            softmax_output = F.softmax(outputs, dim=1)
            softmax_list.append(softmax_output.detach())

        return torch.cat(softmax_list, dim=0).cpu().numpy()

    # Monte Carlo predictions
    preds_mc = [predict(data_loader) for _ in tqdm(range(num))]
    monte_carlo_predictions = np.array(preds_mc)
    # Calculate the softmax probabilities for each Monte Carlo Dropout prediction sample
    softmax_probs_samples = np.exp(monte_carlo_predictions) / np.sum(np.exp(monte_carlo_predictions), axis=-1,
                                                                        keepdims=True)

    # Calculate the softmax probabilities for the expected prediction (average prediction)
    expected_prediction = np.mean(softmax_probs_samples, axis=0)

    # Compute the squared differences for each sample
    squared_diffs = np.square(softmax_probs_samples - expected_prediction)

    # Average the squared differences over all the samples to obtain the predictive variance σ(p)
    predictive_variance = np.mean(squared_diffs, axis=0)
    predictive_variance = np.mean(predictive_variance, axis=1)

    # print("Predictive Variance σ(p):", predictive_variance)

    return predictive_variance


def entro(model, data_loader):
    model.eval().to(device)  # Setting model to evaluation mode
    # Helper function to predict using MC Dropout
    def predict(data_loader):
        softmax_list = []
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            # You can add `.to(device)` if your model is on GPU
            outputs = model(inputs)
            softmax_output = F.softmax(outputs, dim=1)
            softmax_list.append(softmax_output.detach())

        return torch.cat(softmax_list, dim=0).cpu().numpy()

    predictions = predict(data_loader)
    softmax_probs_samples = np.exp(predictions) / np.sum(np.exp(predictions), axis=-1,
                                                                     keepdims=True)
    entropy = -np.sum(softmax_probs_samples * np.log(softmax_probs_samples), axis=-1)

    # print("Entropy:", entropy)

    return entropy


def mp(model, data_loader):
    model.eval().to(device)  # Setting model to evaluation mode
    # Helper function to predict using MC Dropout
    def predict(data_loader):
        softmax_list = []
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            # You can add `.to(device)` if your model is on GPU
            outputs = model(inputs)
            softmax_output = F.softmax(outputs, dim=1)
            softmax_list.append(softmax_output.detach())

        return torch.cat(softmax_list, dim=0).cpu().numpy()

    predictions = predict(data_loader)

    max_pro = 1 - np.max(predictions, axis=1)

    # print("Maximal probability:", max_pro)

    return max_pro

from scipy.stats import dirichlet
from scipy.stats import entropy
def du(model, data_loader, num_samples):
    model.eval().to(device)  # Setting model to evaluation mode
    softmax_list = []
    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            output_logits = model(inputs)
            output_probabilities = F.softmax(output_logits, dim=-1)
            softmax_list.append(output_probabilities.detach())
    predictions = torch.cat(softmax_list, dim=0).cpu().numpy()
    # Compute the parameters of the Dirichlet distribution
    precision = 10  # A hyperparameter that you may need to adjust
    alphas = predictions * precision + 1e-30

    # Sample from the Dirichlet distribution to get distributional uncertainty
    # num_samples = 1000
    distributional_uncertainties = np.array([dirichlet.rvs(alpha, size=num_samples) for alpha in alphas])
    # mean_variances = np.mean(np.var(distributional_uncertainties, axis=1), axis=1)

    # Compute entropy for each set of class probabilities and then the mean entropy
    mean_entropies = np.mean([entropy(sample.T) for sample in distributional_uncertainties], axis=1)

    return mean_entropies
# Usage example:
# model = YourPyTorchModel()
# data_loader = torch.utils.data.DataLoader(YourDataset(), batch_size=256, shuffle=False)
# num = 100
# ekl_py


def h_predict(model, data_loader, num, bnn):
    model.eval().to(device)  # Setting model to evaluation mode
    if not bnn:
        enable_dropout(model)  # Enable dropout for MC Dropout evaluation

    # Helper function to predict using MC Dropout
    def predict(data_loader):
        softmax_list = []
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            # You can add `.to(device)` if your model is on GPU
            outputs = model(inputs)
            softmax_output = F.softmax(outputs, dim=1)
            softmax_list.append(softmax_output.detach())

        return torch.cat(softmax_list, dim=0).cpu().numpy()

    # Monte Carlo predictions
    preds_mc = [predict(data_loader) for _ in tqdm(range(num))]
    monte_carlo_predictions = np.array(preds_mc)
    # Calculate the softmax probabilities for each Monte Carlo Dropout prediction sample
    softmax_probs_samples = np.exp(monte_carlo_predictions) / np.sum(np.exp(monte_carlo_predictions), axis=-1,
                                                                     keepdims=True)

    # Calculate the entropy for each prediction sample
    # entropies_samples = -np.sum(softmax_probs_samples * np.log(softmax_probs_samples), axis=-1)

    # Calculate the expected entropy by averaging the entropies over the samples
    # expected_entropy = np.mean(entropies_samples, axis=0)

    # Calculate the entropy of the averaged prediction (pˆ)
    average_prediction = np.mean(softmax_probs_samples, axis=0)
    entropy_p_hat = -np.sum(average_prediction * np.log(average_prediction), axis=1)

    # Calculate the mutual information MI(θ, y|x, D)
    # mutual_information = entropy_p_hat - expected_entropy

    # print("Mutual Information (MI):", mutual_information)

    return entropy_p_hat
