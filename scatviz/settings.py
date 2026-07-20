"""
Global settings for scatviz

This module provides configurable settings for controlling default behaviors
across the package, such as plot aesthetics, data handling, and output formats.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Settings:
    """
    Global settings for scatviz package.
    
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
        vector_friendly: Whether to use vector-friendly settings
        max_categories: Maximum number of categories to show in plots
        show_progress_bars: Whether to show progress bars
        warn_on_missing: Whether to warn on missing data
        loglevel: Logging level ('debug', 'info', 'warning', 'error')
    """
    
    # Figure settings
    figure_dpi: int = 150
    dpi: int = 150  # Alias for figure_dpi
    figure_format: str = "pdf"
    figure_facecolor: str = "white"
    axes_facecolor: str = "white"
    frameon: bool = True
    transparent: bool = False
    vector_friendly: bool = True
    
    # Font settings
    fontsize: int = 14
    title_fontsize: int = 16
    legend_fontsize: int = 12
    font_family: str = "sans-serif"
    font_style: str = "normal"
    
    # Color settings
    color_map: str = "viridis"
    categorical_color_map: str = "default"  # Will use default scanpy-like colors
    n_colors_default: int = 40
    
    # Plot settings
    max_categories: int = 50
    min_fontsize: int = 8
    
    # Performance settings
    show_progress_bars: bool = True
    warn_on_missing: bool = True
    
    # Logging settings
    loglevel: str = "info"
    
    # Custom settings storage
    _custom: Dict[str, Any] = field(default_factory=dict)
    
    def set(self, **kwargs) -> None:
        """
        Update settings with keyword arguments.
        
        Parameters:
            **kwargs: Setting names and their new values
            
        Examples:
            >>> import scatviz as pys
            >>> pys.settings.set(figure_dpi=300, fontsize=12)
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
        """Reset all settings to default values."""
        self.__dict__ = Settings().__dict__
    
    def __repr__(self) -> str:
        """Return a string representation of current settings."""
        lines = ["scatviz Settings:"]
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)


# Global settings instance
settings = Settings()
