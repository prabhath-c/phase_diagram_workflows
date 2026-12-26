{{ fullname.split(".")[1:] | join(".") | escape | underline }}

.. automodule:: {{ fullname }}
{% if modules %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% endif %}
