"""Streamlit pipeline creator for CHAP (EDD for now).

Run from the CHAP checkout with:

    PYTHONPATH=$PWD:<chess-scanparsers checkout> \\
        streamlit run CHAP/utils/gui/app.py
"""

import importlib
import json
import os

import streamlit as st
import yaml

from CHAP.utils.gui import edd

LOG_LEVELS = ('debug', 'info', 'warning', 'error')


def load_model(path):
    """Return the pydantic model class named like 'edd.models.Foo'."""
    module, name = f'CHAP.{path}'.rsplit('.', 1)
    return getattr(importlib.import_module(module), name)


def parse(text):
    """Parse a form entry as YAML; an empty entry is None."""
    return yaml.safe_load(text) if text.strip() else None


def model_form(key, path, skip=()):
    """Show a widget for each field of a pydantic model.

    :param key: Prefix for the widget keys.
    :param path: Model name, like 'edd.models.Foo'.
    :param skip: Fields to leave out of the form.
    :return: The entered values that differ from the field defaults.
    :rtype: dict
    """
    schema = load_model(path).model_json_schema()
    values = {}
    for name, prop in schema['properties'].items():
        if name in skip:
            continue
        default = prop.get('default')
        options = prop.get('anyOf', [prop])
        types = {p.get('type') for p in options}
        enum = next((p['enum'] for p in options if 'enum' in p), None)
        kwargs = {
            'label': name, 'help': prop.get('description'),
            'key': f'{key}.{name}'}
        if enum is not None:
            choices = ([None] if 'null' in types else []) + list(enum)
            value = st.selectbox(
                options=choices,
                index=choices.index(default) if default in choices else 0,
                **kwargs)
        elif types <= {'boolean', 'null'}:
            value = st.checkbox(value=bool(default), **kwargs)
            if default is None and not value:
                value = None
        else:
            text = st.text_input(
                value='' if default is None else json.dumps(default),
                **kwargs)
            try:
                value = parse(text)
            except yaml.YAMLError:
                st.error(f'{name}: not valid YAML')
                continue
        if value != default:
            values[name] = value
    return values


st.set_page_config(page_title='CHAP pipeline creator', layout='wide')
st.title('CHAP pipeline creator: EDD')

with st.sidebar:
    root = st.text_input('Work directory (root, absolute path)')
    one_file = st.radio(
        'Output', ('One pipeline file', 'One file per stage')
    ) == 'One pipeline file'
    st.subheader('Stages')
    selected = [s for s in edd.STAGES if st.checkbox(s, value=True)]
    st.subheader('Run')
    log_level = st.selectbox('log_level', LOG_LEVELS, index=1)
    interactive = st.checkbox('interactive')
    if one_file:
        outputdir = st.text_input('outputdir', 'output')
        outputdirs = {s: outputdir for s in selected}
    else:
        outputdirs = {
            s: st.text_input(f'outputdir ({s})', f'output_{s}')
            for s in selected}
    st.subheader('Detectors')
    all_ids = st.text_input('All detectors (energy)', '0-19, 21, 22')
    good_ids = st.text_input(
        'Good detectors (tth, map, strain)', '0-19, 21, 22')
    st.subheader('Calibration scan (energy, tth)')
    scan = {
        'station': st.text_input('station', 'id1a3'),
        'spec_file': st.text_input('spec_file'),
        'scan_numbers': parse(st.text_input('scan_numbers', '1')),
    }

if not os.path.isabs(root):
    st.info('Enter the work directory as an absolute path.')
    st.stop()
if not selected:
    st.info('Tick at least one stage.')
    st.stop()
try:
    all_ids, good_ids = edd.parse_ids(all_ids), edd.parse_ids(good_ids)
except ValueError:
    st.error('Detectors: use ids and ranges like "0, 1, 5, 11-14".')
    st.stop()

runs = {
    s: {'root': root, 'outputdir': outputdirs[s],
        'interactive': interactive, 'log_level': log_level}
    for s in selected}
settings, links = {}, {}
for stage in selected:
    with st.expander(stage, expanded=True):
        s = {'detectors': all_ids if stage == 'energy' else good_ids}
        if stage in ('energy', 'tth'):
            s['scan'] = scan
        if stage == 'map':
            s['par_file'] = st.text_input('par file', key='map.par_file')
            s['dataset_id'] = parse(
                st.text_input('dataset_id', '1', key='map.dataset_id'))
            s['scan_numbers'] = parse(
                st.text_input('scan_numbers', key='map.scan_numbers'))
        if stage in edd.CONFIG_SCHEMAS:
            st.markdown('**config**')
            s['config'] = model_form(
                f'{stage}.config', edd.CONFIG_SCHEMAS[stage])
            st.markdown('**detector_config**')
            s['detector_config'] = model_form(
                f'{stage}.detector_config', edd.DETECTOR_SCHEMA,
                skip=('detectors', 'processor_type'))
        for prev in edd.INPUTS.get(stage, ()):
            default = edd.output_path(runs[prev], prev) \
                if prev in selected else ''
            links[prev] = st.text_input(
                f'{edd.OUTPUTS[prev]} (written by {prev})', default)
        settings[stage] = s

st.header('Pipeline files')
pipelines = edd.build_pipelines(selected, settings, runs, links, one_file)
files = [
    (os.path.join(root, filename),
     yaml.safe_dump(pipeline, sort_keys=False, default_flow_style=None))
    for filename, pipeline in pipelines.items()]
for path, text in files:
    st.subheader(path)
    st.code(text, language='yaml')

missing = [prev for prev, path in links.items() if not path]
if missing:
    st.warning(f'Enter the input file from: {", ".join(missing)}')
existing = [path for path, _ in files if os.path.exists(path)]
overwrite = not existing or st.checkbox(
    f'Overwrite existing {", ".join(existing)}')
if st.button('Save', disabled=bool(missing) or not overwrite):
    for path, text in files:
        with open(path, 'w') as f:
            f.write(text)
    st.success(f'Saved {", ".join(path for path, _ in files)}')
