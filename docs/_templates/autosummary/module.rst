{#- structures.base holds an unused stub, whose StructureContainer would be confused with the real one -#}
{%- set hidden = ["base"] if fullname.endswith(".structures") else [] -%}
{{ fullname.split(".")[1:] | join(".") | escape | underline }}

.. automodule:: {{ fullname }}
{% if modules %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules if item not in hidden %}
   {{ item }}
{%- endfor %}
{% endif %}
