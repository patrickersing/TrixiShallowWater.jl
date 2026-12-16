
using OrdinaryDiffEqSSPRK
using Trixi
using TrixiShallowWater

###############################################################################
# Semidiscretization of the shallow water equations

equations = SavageHutterEquations1D(gravity = 9.812, ϵ=1.0 ,δ=40.0/180*pi, φ=40.0/180*pi)

# Traveling shock wave on an inclined plane with φ = δ = ζ = 40°, following Section 4.1 of
# - Min Wang and Xiaohua Zhang (2022)
#   A High-Order WENO Scheme Based on Different Numerical Fluxes for the Savage-Hutter Equations
#   [DOI: 10.3390/math10091482](https://doi.org/10.3390/math10091482)
# The test case originally goes back to
# - Yih-Chin Tai, Sebastian Noelle, J. M. N. T. Gray and Kolumban Hutter (2002)
#   Shock-capturing and front-tracking methods for granular avalanches
#   [DOI: 10.1006/jcph.2001.6946](https://doi.org/10.1006/jcph.2001.6946)
function initial_condition_dam_break(x, t, equations::SavageHutterEquations1D)
    if x[1] < 24
        h = 0.3
        v = 1.3148317
    else
        h = 0.9
        v = 0.1
    end

    ζ = 40/180*π
    ζ_x = 0.0

    h = max(h, 0.0)
    return prim2cons(SVector(h, v, ζ, ζ_x), equations)
end

initial_condition = initial_condition_dam_break
boundary_condition = boundary_condition_slip_wall

###############################################################################
# Get the DG approximation space

surface_flux = FluxLaxFriedrichs(max_abs_speed_naive)

basis = LobattoLegendreBasis(3)

indicator_sc = IndicatorHennemannGassnerShallowWater(equations, basis,
                                                     alpha_max = 0.5,
                                                     alpha_min = 0.001,
                                                     alpha_smooth = true,
                                                     variable = waterheight_pressure)
# The Savage-Hutter equations are not entropy-conservative with a two-point flux, so we use the
# weak form volume integral blended with a finite volume method instead of flux differencing
volume_integral = VolumeIntegralShockCapturingHGType(indicator_sc;
                                                     volume_integral_default = VolumeIntegralWeakForm(),
                                                     volume_integral_blend_high_order = VolumeIntegralWeakForm(),
                                                     volume_integral_blend_low_order = VolumeIntegralPureLGLFiniteVolume(surface_flux))

solver = DGSEM(basis, surface_flux, volume_integral)

###############################################################################
# Create the TreeMesh for the domain [0, 8]

coordinates_min = 0.0
coordinates_max = 36.0

mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 6,
                periodicity = false)

# create the semi discretization object
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver, boundary_conditions = boundary_condition, source_terms = SourceTermSavageHutter(x -> 0.0))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 3.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                     save_analysis = false)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt = 0.5,
                                     save_initial_solution = true,
                                     save_final_solution = true)

stepsize_callback = StepsizeCallback(cfl = 0.7)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback, save_solution, stepsize_callback)

stage_limiter! = PositivityPreservingLimiterShallowWater(variables = (Trixi.waterheight,))

###############################################################################
# run the simulation

sol = solve(ode, SSPRK43(stage_limiter! = stage_limiter!); dt=1.0,
            ode_default_options()..., callback = callbacks, adaptive=false);

summary_callback() # print the timer summary
