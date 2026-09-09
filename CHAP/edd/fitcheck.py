#!/usr/bin/env python
#-*- coding: utf-8 -*-
"""Module for the fit check Processor unique to the EDD workflow.

The fit check assesses the quality of the peak fits underlying the
strain analysis performed by
:class:`~CHAP.edd.processor.StrainAnalysisProcessor`.
"""

# System modules
from typing import Optional

# Third party modules
import numpy as np
from pydantic import (
    confloat,
    conlist,
    model_validator,
)

# Local modules
from CHAP.processor import Processor

# Name of the boolean field flagging the out of bounds map points,
# added next to each checked strain field
FLAG_NAME = 'out_of_bounds'


class FitCheckProcessor(Processor):
    """Processor that checks the quality of the peak fits produced by
    :class:`~CHAP.edd.processor.StrainAnalysisProcessor`.

    The only check performed at this point is a bounds check on the
    fitted strains. For each detector and each material in the strain
    analysis results, three quantities are checked against the same
    pair of bounds:

    - the unconstrained strain of each individual HKL
      (``<material>/unconstrained/<hkl>/strains/values``),
    - the average unconstrained strain over the HKLs
      (``<material>/unconstrained/strain``),
    - the uniform strain (``<material>/uniform/strain``).

    The Rosette strain components
    (``strain_rosette/e_xx|e_yy|e_xy/values``), which the strain
    analysis writes once per map rather than once per detector, are
    checked against the same bounds whenever they are present.

    Every checked field gets a sibling boolean field named
    ``out_of_bounds`` of the same shape, `True` at the map points that
    failed the check, and the input object is returned with those
    fields added. Points whose strain is not finite (`NaN` where the
    peak fit failed) are flagged as well, so that ``~out_of_bounds``
    always selects the usable map points.

    Because this Processor lives outside :mod:`CHAP.edd.processor`,
    refer to it by its fully qualified name in a pipeline
    configuration::

        - edd.fitcheck.FitCheckProcessor:
            strain_bounds: [-0.01, 0.01]

    :ivar strain_bounds: Lower and upper bound on the fitted strain
        (ε, dimensionless), applied to each of the three checked
        quantities, defaults to `[-0.01, 0.01]`.
    :vartype strain_bounds: list[float], optional
    """

    strain_bounds: Optional[conlist(
        min_length=2,
        max_length=2,
        item_type=confloat(allow_inf_nan=False))] = [-0.01, 0.01]

    @model_validator(mode='after')
    def validate_fitcheckprocessor_after(self):
        """Validate the `FitCheckProcessor` class attributes.

        :raises ValueError: If the lower strain bound does not lie
            below the upper one.
        :return: The validated class attributes.
        :rtype: FitCheckProcessor
        """
        low, upp = self.strain_bounds
        if low >= upp:
            raise ValueError(
                f'Invalid strain_bounds ({self.strain_bounds}): the lower '
                'bound must lie below the upper bound')
        return self

    def process(self, data):
        """Check the fitted strains in the strain analysis results
        against `strain_bounds` and return the results with a boolean
        `'out_of_bounds'` field added next to each checked strain
        field.

        :param data: Input data containing the strain analysis
            results.
        :type data: list[PipelineData]
        :raises ValueError: If `data` does not contain a NeXus style
            `NXobject <https://manual.nexusformat.org/classes/base_classes/NXobject.html#index-0>`__
            object.
        :return: The strain analysis results with the out of bounds
            flags added.
        :rtype: nexusformat.nexus.NXobject
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import NXfield
        # pylint: enable=no-name-in-module

        nxobject = self.get_data(data, remove=False)
        low, upp = self.strain_bounds

        num_checked = 0
        num_flagged_fields = 0
        num_points = 0
        num_flagged_points = 0
        for nxgroup, signal in self._strain_fields(nxobject):
            values = nxgroup[signal].nxdata
            if values is None:
                # No strain values yet, e.g. the setup stage of the
                # strain analysis
                self.logger.debug(
                    f'Skipping {nxgroup.nxpath}/{signal} (no data)')
                continue
            values = np.asarray(values, dtype=np.float64)
            finite = np.isfinite(values)
            flags = ~(finite & (values >= low) & (values <= upp))

            if FLAG_NAME in nxgroup:
                del nxgroup[FLAG_NAME]
            nxgroup[FLAG_NAME] = NXfield(
                value=flags,
                attrs={
                    'long_name': f'{signal} outside [{low}, {upp}]',
                    'strain_bounds': [low, upp],
                    'checked_field': signal,
                })

            num_checked += 1
            num_points += values.size
            num_flagged = int(flags.sum())
            if num_flagged:
                num_flagged_fields += 1
                num_flagged_points += num_flagged
                num_nonfinite = int((~finite).sum())
                worst = (f'{np.abs(values[finite]).max():.4g}'
                         if finite.any() else 'n/a')
                self.logger.warning(
                    f'{nxgroup.nxpath}/{signal}: {num_flagged} of '
                    f'{values.size} points outside [{low}, {upp}] '
                    f'({num_nonfinite} not finite, '
                    f'largest |strain| {worst})')

        if not num_checked:
            self.logger.warning(
                'No strain fields found to check -- is this the output of '
                'edd.processor.StrainAnalysisProcessor?')
        else:
            self.logger.info(
                f'Checked {num_points} strain values over {num_checked} '
                f'fields against [{low}, {upp}]: {num_flagged_points} '
                f'flagged over {num_flagged_fields} fields')

        return nxobject

    def _strain_fields(self, nxobject):
        """Yield each strain field in the strain analysis results that
        is subject to the bounds check.

        :param nxobject: Strain analysis results.
        :type nxobject: nexusformat.nexus.NXobject
        :return: The group holding each strain field and the name of
            the field within that group.
        :rtype: Iterator[tuple[nexusformat.nexus.NXgroup, str]]
        """
        for nxgroup in nxobject.walk():
            if nxgroup.nxclass == 'NXdetector':
                yield from self._peak_strain_fields(nxgroup)
            elif nxgroup.nxname == 'strain_rosette':
                yield from self._rosette_strain_fields(nxgroup)

    @staticmethod
    def _peak_strain_fields(nxdetector):
        """Yield the uniform, average unconstrained and per HKL
        unconstrained strain field of each material of a detector.

        :param nxdetector: Strain analysis results for one detector.
        :type nxdetector: nexusformat.nexus.NXdetector
        :return: The group holding each strain field and the name of
            the field within that group.
        :rtype: Iterator[tuple[nexusformat.nexus.NXgroup, str]]
        """
        for nxmaterial in nxdetector.entries.values():
            if nxmaterial.nxclass != 'NXcollection':
                continue
            # The uniform strain
            if 'uniform' in nxmaterial and 'strain' in nxmaterial['uniform']:
                yield nxmaterial['uniform'], 'strain'
            if 'unconstrained' not in nxmaterial:
                continue
            nxunconstrained = nxmaterial['unconstrained']
            # The unconstrained strain averaged over the HKLs
            if 'strain' in nxunconstrained:
                yield nxunconstrained, 'strain'
            # The unconstrained strain of each individual HKL
            for nxhkl in nxunconstrained.entries.values():
                if (nxhkl.nxclass == 'NXparameters'
                        and 'strains' in nxhkl
                        and 'values' in nxhkl['strains']):
                    yield nxhkl['strains'], 'values'

    @staticmethod
    def _rosette_strain_fields(nxrosette):
        """Yield the strain field of each Rosette strain component.

        :param nxrosette: Rosette strains for the map.
        :type nxrosette: nexusformat.nexus.NXparameters
        :return: The group holding each strain field and the name of
            the field within that group.
        :rtype: Iterator[tuple[nexusformat.nexus.NXgroup, str]]
        """
        for nxcomponent in nxrosette.entries.values():
            if (nxcomponent.nxclass == 'NXdata'
                    and 'values' in nxcomponent):
                yield nxcomponent, 'values'
