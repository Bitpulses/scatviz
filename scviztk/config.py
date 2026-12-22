"""
Global config for scviztk

This module provides configurable config for controlling default behaviors
across the package, such as plot aesthetics, data handling, and output formats.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Config:
    """
    Global config for scviztk package.
    
    Attributes:
        figure_dpi: Default DPI for saved figures
        figure_format: Default format for saving figures ('pdf', 'png', 'svg')
        figure_facecolor: Default figure facecolor
        axes_facecolor: Default axes facecolor
        frameon: Whether to show frame around plots
        fontsize: Default fontsize for plot labels
        title_fontsize: Default fontsize for plot titles
        legend_fontsize: Default fontsize for legends
        color_map: Default colormap for continuous values
        categorical_color_map: Default colormap for categorical values
        transparent: Whether to use transparent backgrounds
        vector_friendly: Whether to use vector-friendly config
        max_categories: Maximum number of categories to show in plots
        show_progress_bars: Whether to show progress bars
        warn_on_missing: Whether to warn on missing data
        loglevel: Logging level ('debug', 'info', 'warning', 'error')
    """
    
    # Figure config
    figure_dpi: int = 150
    figure_format: str = "pdf"
    figure_facecolor: str = "white"
    axes_facecolor: str = "white"
    frameon: bool = True
    transparent: bool = False
    vector_friendly: bool = True
    
    # Font config
    fontsize: int = 14
    title_fontsize: int = 16
    legend_fontsize: int = 12
    font_family: str = "sans-serif"
    font_style: str = "normal"
    
    # Color config
    color_map: str = "viridis"
    categorical_color_map: str = "default"  # Will use default scanpy-like colors
    n_colors_default: int = 40
    
    # Plot config
    max_categories: int = 50
    min_fontsize: int = 8
    
    # Performance config
    show_progress_bars: bool = True
    warn_on_missing: bool = True
    
    # Logging config
    loglevel: str = "info"
    
    # Custom config storage
    _custom: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def dpi(self) -> int:
        """Alias for :attr:`figure_dpi` (the two are always kept in sync)."""
        return self.figure_dpi

    @dpi.setter
    def dpi(self, value: int) -> None:
        self.figure_dpi = value

    def set(self, **kwargs) -> None:
        """
        Update config with keyword arguments.
        
        Parameters:
            **kwargs: Setting names and their new values
            
        Examples:
            >>> import scviztk as scv
            >>> scv.config.set(figure_dpi=300, fontsize=12)
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self._custom[key] = value
    
    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """
        Get a setting value.
        
        Parameters:
            key: Setting name
            default: Default value if setting doesn't exist
            
        Returns:
            Setting value or default
        """
        if hasattr(self, key):
            return getattr(self, key)
        return self._custom.get(key, default)
    
    def reset(self) -> None:
        """Reset all config to default values."""
        self.__dict__ = Config().__dict__
    
    def __repr__(self) -> str:
        """Return a string representation of current config."""
        lines = ["scviztk config:"]
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)


# Global config instance
config = Config()
