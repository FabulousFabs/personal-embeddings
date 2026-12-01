"""Non-linear network.

Contains the implementation of the default non-linear network that we 
present in the paper.
"""

from omegaconf import DictConfig, OmegaConf

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import make_activation
from .delta import Delta

from typing import Dict

class NonLinear(nn.Module):
    """Create a simple non-linear network.
    
    This is to probe the nature of individual semantic changes. This 
    class effectively models
    
        Z_S = X + ϕ(A X + b) + ϕ(A_S X + b_S)
    
    where A is our weight matrix. Unlike the delta network, therefore, 
    this class does not employ an encoder/latent/decoder architecture, 
    but does allow the model to make non-linear changes.
    
    Note that, technically, this description is inaccurate given that 
    the network uses two hidden layers. The notation is, therefore, 
    more illustrative of the general approach, not the exact implemen-
    tation.
    """
    
    def __init__(self, cfg: DictConfig, n_dim: int, n_subjects: int):
        """Initialise a non-linear network.
        
        Parameters
        ----------
        cfg : DictConfig
            Hydra configuration.
        n_dim : int
            Number of input dimensions.
        n_subjects : int
            Number of subjects.
        """
        
        super().__init__()
        
        # setup config
        self.cfg = cfg
        self.n_dim = n_dim
                
        self.delta = Delta(
            cfg,
            n_dim,
            n_subjects
        )
    
    def forward(self, X: torch.Tensor, subject_ids: torch.Tensor, context: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute forward pass.
        
        Parameters
        ----------
        X : torch.Tensor
            Input data of shape `(n_batch, n_features)`.
        subject_ids : torch.Tensor
            Subject numbers of shape `(n_batch,)`.
        context : torch.Tensor
            Context data of shape `(n_batch, n_context, n_features)`.
        
        Returns
        -------
        y : torch.Tensor
            Output data of shape `(n_batch, n_features)`.
        """
        
        return self.delta(X, subject_ids, context)
