"""Absolute radiometric calibration of the KREPES3 filtered Alvium camera (point-source method).

Modules:
    source      lamp certificate, in-band radiance through the filter, irradiance of a lit aperture
    photometry  find the source image, aperture + background-annulus photometry
    camera      the real Alvium (through obs_cameras, same yaml as flight) and a simulated camera
    session     the capture loop (levels, survey, plan, capture, monitor, blocked check)
    fit         joint level x setting fit, absolute scale and pupil offset, separable map
    product     the calibration product: load it and convert counts to irradiance
"""
