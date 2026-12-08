"""
Data loading module for the LeadScore AI system.
Handles loading and initial processing of lead data from various sources.
"""

import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any
import logging
from pathlib import Path

from ..core import constants

logger = logging.getLogger(__name__)


def repair_excel_decimal(value: Any) -> float:
    """Recover a decimal that Excel auto-converted into a date.

    Spreadsheets in a day-first locale turn text such as ``11.6`` into the date
    11 June. The original number is ``day + month / 10``, which is exact for values
    with one decimal digit (``.1`` to ``.9``). Real numbers and numeric strings are
    returned unchanged.
    """
    if isinstance(value, datetime):
        return float(value.day + value.month / 10)
    return float(value)


class DataLoader:
    """
    Handles loading and initial processing of lead data.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config: Configuration dictionary with data paths and settings
        """
        self.config = config or {}
        # `path` is the config key (data.path); `data_path` is kept for older callers.
        self.data_path = self.config.get('path') or self.config.get('data_path', 'data/raw/')
        self.file_name = self.config.get('file_name', 'data.xlsx')
        self.sheet_name = self.config.get('sheet_name', 1)
        
    def load_excel_data(self, file_path: str, sheet_name: int = 1) -> pd.DataFrame:
        """
        Load data from Excel file with proper handling of datetime conversion.
        
        Args:
            file_path: Path to the Excel file
            sheet_name: Sheet number or name to load (default: 1)
            
        Returns:
            DataFrame with loaded and initially processed data
        """
        try:
            logger.info(f"Loading data from {file_path}, sheet {sheet_name}")
            
            # Load the Excel file
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            
            # Handle the datetime conversion issue for revenue column
            if 'faturamento_anual_milhoes' in df.columns:
                df['faturamento_anual_milhoes'] = df['faturamento_anual_milhoes'].apply(
                    repair_excel_decimal
                )
            
            # Convert created_at to datetime if it exists
            if 'created_at' in df.columns:
                df['created_at'] = pd.to_datetime(df['created_at'])
            
            logger.info(f"Successfully loaded {len(df)} records with {len(df.columns)} columns")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {str(e)}")
            raise
    
    def load_csv_data(self, file_path: str) -> pd.DataFrame:
        """Load the anonymized CSV export (UTF-8)."""
        df = pd.read_csv(file_path, encoding='utf-8')
        if 'created_at' in df.columns:
            df['created_at'] = pd.to_datetime(df['created_at'])
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns from {file_path}")
        return df

    def load_default_data(self) -> pd.DataFrame:
        """
        Load the default dataset from the configured data path.
        
        Returns:
            DataFrame with the default lead dataset
        """
        default_path = Path(self.data_path) / self.file_name
        if default_path.suffix.lower() == '.csv':
            return self.load_csv_data(str(default_path))
        return self.load_excel_data(str(default_path), sheet_name=self.sheet_name)
    
    def validate_required_columns(self, df: pd.DataFrame) -> bool:
        """
        Validate that the DataFrame contains all required columns.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if all required columns are present
        """
        required_columns = constants.REQUIRED_COLUMNS
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        logger.info("All required columns are present")
        return True
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get a summary of the loaded data.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with data summary statistics
        """
        summary = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.to_dict(),
            'conversion_rate': df.get('converted', pd.Series()).mean() if 'converted' in df.columns else None,
            'date_range': {
                'min_date': df['created_at'].min() if 'created_at' in df.columns else None,
                'max_date': df['created_at'].max() if 'created_at' in df.columns else None
            }
        }
        
        return summary
