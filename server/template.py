"""Helpers shared with server/template_q4m.py (the jinja2 filters / globals configured as transformers configures them)."""
import json
from datetime import datetime


class TemplateError(ValueError):
    pass


def _raise(msg):
    raise TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _strftime_now(fmt):
    return datetime.now().strftime(fmt)

