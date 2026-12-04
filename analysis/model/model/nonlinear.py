"""Non-linear network.

Contains the implementation of the default non-linear network that we 
present in the paper.
"""

from omegaconf import DictConfig, OmegaConf

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import make_activation
from .latent import make_latent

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
                
        # if required, setup latent layers
        if self.cfg.model.latent.enable:
            self.latent = []
            
            n_latent = n_dim
            n_hidden = self.cfg.model.hidden if len(self.cfg.model.latent.layers) > 1 else n_dim
            
            for i, layer in enumerate(self.cfg.model.latent.layers):
                self.latent += [
                    make_latent(self.cfg.model.latent.layers[layer].type)(
                        self.cfg.model.latent.layers[layer], n_latent, n_subjects,
                        n_hidden = n_hidden
                    )
                ]
                
                n_latent = n_hidden
                
                if i >= (len(self.cfg.model.latent.layers) - 2):
                    n_hidden = n_dim
            
            self.latent = nn.ModuleList(self.latent)
    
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
        
        # setup outputs
        outputs = {}
        
        # setup current
        current = X
        
        if self.cfg.model.latent.enable:
            for layer in self.latent:
                current = layer(current, subject_ids)

        # track and residualise
        outputs['delta'] = current
                
        current = X + current
        outputs['final'] = current
        
        return outputs
