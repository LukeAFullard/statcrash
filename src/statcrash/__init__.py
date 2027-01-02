"""statcrash: crash tests for statistical methods."""
from . import truth
from .api import Finding, Report, assert_calibrated, crash_test, repair, scan
from .analysis import AnalysisReport, check_analysis, repair_analysis
from .intervals import IntervalReport, check_interval
from .claims import ClaimReport, check_claim, read_claim
from .article import ArticleReport, Source, check_article
from .adapt import extract_interval, extract_p, infer_design
from .designs import DESIGNS, Axis, Design

__version__ = "0.1.0"
__all__ = ["crash_test", "assert_calibrated", "repair", "scan", "infer_design", "extract_p",
           "DESIGNS", "Design", "Axis", "Report", "Finding", "truth",
           "check_analysis", "repair_analysis", "AnalysisReport",
           "check_interval", "extract_interval", "IntervalReport",
           "check_claim", "read_claim", "ClaimReport", "check_article", "ArticleReport", "Source"]
