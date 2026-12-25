"""Scoped clinical research styling for Medical Image Diagnosis System.

Uses narrow selectors so Streamlit widgets, icons, alerts, and keyboard focus remain intact.
"""
from __future__ import annotations

CLINICAL_CSS = """
<style>
  .med-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-left: 4px solid #0F766E;
    margin-bottom: 12px;
  }
  .med-title { font-size: 1.35rem; font-weight: 700; margin: 0; }
  .med-sub { font-size: 0.88rem; opacity: 0.85; margin: 2px 0 0 0; }
  .med-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
  }
  .med-badge-ok { background: #065F46; color: #ECFDF5; }
  .med-badge-off { background: #991B1B; color: #FEF2F2; }
  div[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-top: 3px solid #0F766E;
    border-radius: 8px;
    padding: 10px 12px;
  }
</style>
"""
