"""EDD stages for the CHAP pipeline creator.

The stages run in the order energy -> tth -> map -> strain and are
linked through files: a stage reads the file an earlier stage wrote.
"""

import os

STAGES = ('energy', 'tth', 'map', 'strain')

# Pydantic model of each stage's processor `config`
CONFIG_SCHEMAS = {
    'energy': 'edd.models.MCAEnergyCalibrationConfig',
    'tth': 'edd.models.MCATthCalibrationConfig',
    'strain': 'edd.models.StrainAnalysisConfig',
}

# Pydantic model of the processors' `detector_config`
DETECTOR_SCHEMA = 'edd.models.MCADetectorConfig'

# The file each stage writes that a later stage reads
OUTPUTS = {
    'energy': 'energy_calibration_result.yaml',
    'tth': 'tth_calibration_result.yaml',
    'map': 'map.nxs',
}

# The earlier stages whose output each stage reads
INPUTS = {'tth': ('energy',), 'strain': ('map', 'tth')}


def parse_ids(text):
    """Parse detector ids such as '0, 1, 5, 11-14, 21' into a list.

    :param text: Comma separated ids and inclusive id ranges.
    :type text: str
    :return: Detector ids.
    :rtype: list[int]
    """
    ids = []
    for part in text.replace(' ', '').split(','):
        if not part:
            continue
        if '-' in part:
            first, last = part.split('-')
            ids += list(range(int(first), int(last) + 1))
        else:
            ids.append(int(part))
    return ids


def output_path(run, stage):
    """Return the absolute path of the file a stage writes.

    :param run: The stage's CHAP `config` block.
    :type run: dict
    :param stage: Stage name.
    :type stage: str
    :rtype: str
    """
    return os.path.join(run['root'], run['outputdir'], OUTPUTS[stage])


def _detectors(ids):
    return {'detectors': [{'id': i} for i in ids]}


def _spec_reader(scan, ids):
    return {'common.SpecReader': {
        'config': {
            'station': scan['station'],
            'experiment_type': 'EDD',
            'spec_scans': [{
                'spec_file': scan['spec_file'],
                'scan_numbers': scan['scan_numbers']}]},
        'detector_config': _detectors(ids)}}


def _yaml_writer(stage):
    return {'common.YAMLWriter': {
        'filename': OUTPUTS[stage],
        'force_overwrite': True,
        'schema': CONFIG_SCHEMAS[stage]}}


def _image_writer():
    return {'common.ImageWriter': {
        'outputdir': 'saved_figures', 'force_overwrite': True}}


def energy_steps(s, links):
    """Energy calibration on the calibration scan."""
    return [
        _spec_reader(s['scan'], s['detectors']),
        {'edd.MCAEnergyCalibrationProcessor': {
            'config': s['config'],
            'detector_config': s['detector_config'],
            'save_figures': True,
            'schema': CONFIG_SCHEMAS['energy']}},
        _yaml_writer('energy'),
        _image_writer(),
    ]


def tth_steps(s, links):
    """2theta calibration, starting from the energy calibration."""
    return [
        _spec_reader(s['scan'], s['detectors']),
        {'common.YAMLReader': {
            'filename': links['energy'],
            'schema': CONFIG_SCHEMAS['energy']}},
        {'edd.MCATthCalibrationProcessor': {
            'config': s['config'],
            'detector_config': s['detector_config'],
            'save_figures': True,
            'schema': CONFIG_SCHEMAS['tth']}},
        _yaml_writer('tth'),
        _image_writer(),
    ]


def map_steps(s, links):
    """Map of the sample scans, read from a par file."""
    schema = 'common.models.map.MapConfig'
    return [
        {'edd.EddMapReader': {
            'filename': s['par_file'],
            'dataset_id': s['dataset_id'],
            'scan_numbers': s['scan_numbers'],
            'schema': schema}},
        {'common.YAMLWriter': {
            'filename': 'map_config.yaml',
            'force_overwrite': True,
            'schema': schema}},
        {'common.MapProcessor': {'detector_config': _detectors(s['detectors'])}},
        {'common.NexusWriter': {
            'filename': OUTPUTS['map'], 'force_overwrite': True}},
    ]


def strain_steps(s, links):
    """Strain analysis of the map, with the 2theta calibration."""
    return [
        {'common.NexusReader': {'filename': links['map']}},
        {'common.YAMLReader': {
            'filename': links['tth'],
            'schema': CONFIG_SCHEMAS['tth']}},
        {'edd.StrainAnalysisProcessor': {
            'config': s['config'],
            'detector_config': {
                **s['detector_config'], **_detectors(s['detectors'])},
            'save_figures': True}},
        {'common.NexusWriter': {
            'filename': 'strain.nxs', 'force_overwrite': True}},
        _image_writer(),
    ]


STEPS = {
    'energy': energy_steps,
    'tth': tth_steps,
    'map': map_steps,
    'strain': strain_steps,
}


def build_pipelines(selected, settings, runs, links, one_file):
    """Build the pipeline YAML contents.

    :param selected: Stages to include, in `STAGES` order.
    :type selected: list[str]
    :param settings: Stage settings, keyed by stage.
    :type settings: dict
    :param runs: CHAP `config` block, keyed by stage (the same block
        for every stage when `one_file` is True).
    :type runs: dict
    :param links: Absolute paths of the files stages read, keyed by
        the stage that wrote them.
    :type links: dict
    :param one_file: Put all stages in one pipeline file as separate
        sections, else write one pipeline file per stage.
    :type one_file: bool
    :return: Pipeline contents, keyed by pipeline file name.
    :rtype: dict
    """
    if one_file:
        pipeline = {'config': runs[selected[0]]}
        for stage in selected:
            pipeline[stage] = STEPS[stage](settings[stage], links)
        return {'pipeline_edd.yaml': pipeline}
    return {
        f'pipeline_{stage}.yaml': {
            'config': runs[stage],
            stage: STEPS[stage](settings[stage], links)}
        for stage in selected}
