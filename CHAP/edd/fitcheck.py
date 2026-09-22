#!/usr/bin/env python
#-*- coding: utf-8 -*-
"""Module for the fit check Processor unique to the EDD workflow.

The fit check assesses the quality of the peak fits underlying the
strain analysis performed by
:class:`~CHAP.edd.processor.StrainAnalysisProcessor`.
"""

# System modules
from json import loads
import re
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
# placed at the path of each checked strain field in the returned tree
FLAG_NAME = 'out_of_bounds'


def _hkl_key(hkl):
    """Return an HKL as a tuple of three integers.

    :param hkl: HKL as the name of its strain analysis group (e.g.
        ``1_1_0``) or as an entry of the ``hkls`` attribute of
        ``included_peaks``.
    :type hkl: str | list[int]
    :raises ValueError: If `hkl` does not hold exactly three integers.
    :return: The HKL.
    :rtype: tuple[int, int, int]
    """
    indices = re.findall(r'-?\d+', hkl) if isinstance(hkl, str) else hkl
    try:
        key = tuple(int(i) for i in indices)
    except (TypeError, ValueError):
        key = ()
    if len(key) != 3:
        raise ValueError(f'Unable to read an HKL from {hkl!r}')
    return key


class FitCheckProcessor(Processor):
    """Processor that checks the quality of the peak fits produced by
    :class:`~CHAP.edd.processor.StrainAnalysisProcessor`.

    The only check performed at this point is a bounds check on the
    fitted strains. For each detector and each material in the strain
    analysis results, three quantities are checked against the same
    pair of bounds:

    - the unconstrained strain of each individual HKL
      (``<material>/unconstrained/<hkl>/strains/values``), only at
      the map points where that HKL was included in the peak fit
      according to ``data/included_peaks``,
    - the average unconstrained strain over the HKLs
      (``<material>/unconstrained/strain``),
    - the uniform strain (``<material>/uniform/strain``).

    The Rosette strain components
    (``strain_rosette/e_xx|e_yy|e_xy/values``), which the strain
    analysis writes once per map rather than once per detector, are
    checked against the same bounds whenever they are present.

    The input is never modified (it is normally opened read-only).
    Instead a new tree is returned that holds only the results: for
    every checked field a boolean ``out_of_bounds`` field of the same
    shape, `True` at the map points that failed the check, at the same
    path as the checked field. The strain analysis `NXprocess`
    ``<entry>_strainanalysis`` becomes ``<entry>_fitcheck``, which
    records the bounds used. Points whose strain is not finite (`NaN`
    where the peak fit failed) are flagged as well, so that
    ``~out_of_bounds`` selects the usable map points. The exception
    is the strain of an individual HKL, where the points at which
    that HKL was excluded from the peak fit are never flagged: select
    its usable points with ``~out_of_bounds & included_peaks[:, i]``
    instead, with ``i`` the column of that HKL.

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
        against `strain_bounds`.

        :param data: Input data containing the strain analysis
            results.
        :type data: list[PipelineData]
        :raises ValueError: If `data` does not contain a NeXus style
            `NXobject <https://manual.nexusformat.org/classes/base_classes/NXobject.html#index-0>`__
            object, or if a detector with individual HKL strains
            lacks a usable ``data/included_peaks`` mask.
        :return: A new tree holding an `'out_of_bounds'` field for each
            checked strain field, at the same path as that field; the
            input is not modified.
        :rtype: nexusformat.nexus.NXroot
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import (
            NXfield,
            NXroot,
        )
        # pylint: enable=no-name-in-module

        nxobject = self.get_data(data, remove=False)
        low, upp = self.strain_bounds

        nxroot = NXroot()
        num_checked_fields = 0
        num_flagged_fields = 0
        num_points = 0
        num_flagged_points = 0
        for nxgroup, signal, included in self._strain_fields(nxobject):
            values = nxgroup[signal].nxdata
            if values is None:
                # No strain values yet, e.g. the setup stage of the
                # strain analysis
                self.logger.debug(
                    f'Skipping {nxgroup.nxpath}/{signal} (no data)')
                continue
            values = np.asarray(values, dtype=np.float64)
            if included is None:
                # Check every map point
                included = np.ones(values.shape, dtype=bool)
            elif included.shape != values.shape:
                raise ValueError(
                    f'Shape of included_peaks column {included.shape} does '
                    f'not match that of {nxgroup.nxpath}/{signal} '
                    f'{values.shape}')
            finite = np.isfinite(values)
            flags = included & ~(finite & (values >= low) & (values <= upp))

            self._output_group(nxgroup, nxroot)[FLAG_NAME] = NXfield(
                value=flags,
                attrs={
                    'long_name': f'{signal} outside [{low}, {upp}]',
                    'strain_bounds': [low, upp],
                    'checked_field': f'{nxgroup.nxpath}/{signal}',
                })

            num_checked_fields += 1
            num_included = int(included.sum())
            num_points += num_included
            num_flagged = int(flags.sum())
            if num_flagged:
                num_flagged_fields += 1
                num_flagged_points += num_flagged
                num_nonfinite = int((included & ~finite).sum())
                finite_included = included & finite
                worst = (f'{np.abs(values[finite_included]).max():.4g}'
                         if finite_included.any() else 'n/a')
                self.logger.warning(
                    f'{nxgroup.nxpath}/{signal}: {num_flagged} of '
                    f'{num_included} checked points outside '
                    f'[{low}, {upp}] ({num_nonfinite} not finite, '
                    f'largest |strain| {worst})')

        if not num_checked_fields:
            self.logger.warning(
                'No strain fields found to check -- is this the output of '
                'edd.processor.StrainAnalysisProcessor?')
        else:
            self.logger.info(
                f'Checked {num_points} strain values over '
                f'{num_checked_fields} fields against [{low}, {upp}]: '
                f'{num_flagged_points} flagged over '
                f'{num_flagged_fields} fields')

        return nxroot

    def _output_group(self, nxgroup, nxroot):
        """Return the group in the output tree at the same path as a
        group in the strain analysis results, creating it and any
        missing parent groups with the same NeXus classes.

        :param nxgroup: Group in the strain analysis results.
        :type nxgroup: nexusformat.nexus.NXgroup
        :param nxroot: Output tree.
        :type nxroot: nexusformat.nexus.NXroot
        :return: The matching group in the output tree.
        :rtype: nexusformat.nexus.NXgroup
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import NXgroup
        # pylint: enable=no-name-in-module

        # Follow the parent groups rather than the path, whose form
        # differs for strain analysis results without an NXroot
        nxsources = []
        while nxgroup is not None:
            nxsources.append(nxgroup)
            nxgroup = nxgroup.nxgroup
        nxtarget = nxroot
        for nxsource in reversed(nxsources):
            if nxsource.nxclass == 'NXroot':
                continue
            if nxsource.nxclass == 'NXprocess':
                nxtarget = self._output_nxprocess(nxsource, nxtarget)
            else:
                name = nxsource.nxname
                if name not in nxtarget:
                    nxtarget[name] = NXgroup(nxclass=nxsource.nxclass)
                nxtarget = nxtarget[name]
        return nxtarget

    def _output_nxprocess(self, nxprocess, nxtarget):
        """Return the fit check `NXprocess` in the output tree that
        corresponds to a strain analysis `NXprocess`, creating it if
        needed: ``<entry>_strainanalysis`` becomes ``<entry>_fitcheck``.

        :param nxprocess: Strain analysis `NXprocess`.
        :type nxprocess: nexusformat.nexus.NXprocess
        :param nxtarget: Output group to hold the fit check
            `NXprocess`.
        :type nxtarget: nexusformat.nexus.NXgroup
        :return: The fit check `NXprocess`.
        :rtype: nexusformat.nexus.NXprocess
        """
        # Third party modules
        # pylint: disable=no-name-in-module
        from nexusformat.nexus import (
            NXfield,
            NXprocess,
        )
        # pylint: enable=no-name-in-module

        name = f"{nxprocess.nxname.removesuffix('_strainanalysis')}_fitcheck"
        if name not in nxtarget:
            nxtarget[name] = NXprocess()
            nxtarget[name].strain_bounds = NXfield(value=self.strain_bounds)
        return nxtarget[name]

    def _strain_fields(self, nxobject):
        """Yield each strain field in the strain analysis results that
        is subject to the bounds check.

        :param nxobject: Strain analysis results.
        :type nxobject: nexusformat.nexus.NXobject
        :return: The group holding each strain field, the name of the
            field within that group and the map points to check, or
            `None` to check them all.
        :rtype: Iterator[tuple[nexusformat.nexus.NXgroup, str,
            numpy.ndarray | None]]
        """
        for nxgroup in nxobject.walk():
            if nxgroup.nxclass == 'NXdetector':
                yield from self._peak_strain_fields(nxgroup)
            elif nxgroup.nxname == 'strain_rosette':
                yield from self._rosette_strain_fields(nxgroup)

    @classmethod
    def _peak_strain_fields(cls, nxdetector):
        """Yield the uniform, average unconstrained and per HKL
        unconstrained strain field of each material of a detector.
        Each HKL strain is only checked at the map points where that
        HKL was included in the peak fit.

        :param nxdetector: Strain analysis results for one detector.
        :type nxdetector: nexusformat.nexus.NXdetector
        :raises ValueError: If the detector has HKL strains but no
            usable included peaks mask, or if the mask does not list
            an HKL exactly once.
        :return: The group holding each strain field, the name of the
            field within that group and the map points to check, or
            `None` to check them all.
        :rtype: Iterator[tuple[nexusformat.nexus.NXgroup, str,
            numpy.ndarray | None]]
        """
        included_peaks, columns = None, {}
        for nxmaterial in nxdetector.entries.values():
            if nxmaterial.nxclass != 'NXcollection':
                continue
            # The uniform strain
            if 'uniform' in nxmaterial and 'strain' in nxmaterial['uniform']:
                yield nxmaterial['uniform'], 'strain', None
            if 'unconstrained' not in nxmaterial:
                continue
            nxunconstrained = nxmaterial['unconstrained']
            # The unconstrained strain averaged over the HKLs
            if 'strain' in nxunconstrained:
                yield nxunconstrained, 'strain', None
            # The unconstrained strain of each individual HKL
            for nxhkl in nxunconstrained.entries.values():
                if (nxhkl.nxclass == 'NXparameters'
                        and 'strains' in nxhkl
                        and 'values' in nxhkl['strains']):
                    if included_peaks is None:
                        included_peaks, columns = cls._included_peaks(
                            nxdetector)
                    hkl_columns = columns.get(_hkl_key(nxhkl.nxname), [])
                    if len(hkl_columns) != 1:
                        raise ValueError(
                            f'{nxhkl.nxpath}: expected one column in '
                            'included_peaks for this HKL, found '
                            f'{len(hkl_columns)}')
                    yield (nxhkl['strains'], 'values',
                           included_peaks[:, hkl_columns[0]])

    @staticmethod
    def _included_peaks(nxdetector):
        """Return the included peaks mask of a detector and the
        columns of each HKL in it.

        :param nxdetector: Strain analysis results for one detector.
        :type nxdetector: nexusformat.nexus.NXdetector
        :raises ValueError: If the mask is missing, not filled or
            inconsistent with its ``hkls`` attribute.
        :return: The mask, `True` where an HKL was included in the
            peak fit, of shape (number of map points, number of fit
            HKLs), and the columns of the mask holding each HKL.
        :rtype: numpy.ndarray, dict[tuple[int, int, int], list[int]]
        """
        path = f'{nxdetector.nxpath}/data/included_peaks'
        if ('data' not in nxdetector
                or 'included_peaks' not in nxdetector['data']):
            raise ValueError(
                f'Missing {path}, needed to check the HKL strains')
        nxfield = nxdetector['data']['included_peaks']
        included_peaks = nxfield.nxdata
        if included_peaks is None:
            raise ValueError(f'{path} is not filled')
        included_peaks = np.asarray(included_peaks, dtype=bool)
        if 'hkls' not in nxfield.attrs:
            raise ValueError(f'{path} has no hkls attribute')
        hkls = loads(nxfield.attrs['hkls'])
        if (included_peaks.ndim != 2 or not isinstance(hkls, list)
                or len(hkls) != included_peaks.shape[1]):
            raise ValueError(
                f'{path} of shape {included_peaks.shape} does not match '
                f'its hkls attribute ({hkls})')
        columns = {}
        for column, hkl in enumerate(hkls):
            columns.setdefault(_hkl_key(hkl), []).append(column)
        return included_peaks, columns

    @staticmethod
    def _rosette_strain_fields(nxrosette):
        """Yield the strain field of each Rosette strain component.

        :param nxrosette: Rosette strains for the map.
        :type nxrosette: nexusformat.nexus.NXparameters
        :return: The group holding each strain field, the name of the
            field within that group and `None` to check all map
            points.
        :rtype: Iterator[tuple[nexusformat.nexus.NXgroup, str, None]]
        """
        for nxcomponent in nxrosette.entries.values():
            if (nxcomponent.nxclass == 'NXdata'
                    and 'values' in nxcomponent):
                yield nxcomponent, 'values', None
