
using OrdinaryDiffEqSSPRK
using Trixi
using TrixiShallowWater

###############################################################################
# Semidiscretization of the shallow water equations

equations = SavageHutterEquations2D(gravity = 9.812, ϵ=1.0 ,δ=30.0/180*pi, φ=30.0/180*pi, threshold_limiter = 1e-6)

function gradient_callback(u_ode, integrator, semi, t)
    u = Trixi.wrap_array(u_ode, semi)   # Create array from vector of ODE solution
    #u_old = Trixi.wrap_array(integrator.uprev, semi)   # Create array from vector of ODE solution
    @unpack mesh, equations, solver, cache = semi #Trixi.mesh_equations_solver_cache(semi)# Unpack cache, dg -> solver
    dg = solver
    #@unpack derivative_dhat = dg.basis
    derivative_dhat = dg.basis.derivative_matrix

    Trixi.@threaded for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            u[5, i, j, element] = 0.0
            u[6, i, j, element] = 0.0
        end

        for j in eachnode(dg), i in eachnode(dg)
            u_node = cons2prim(Trixi.get_node_vars(u, equations, dg, i, j, element), equations)
            for ii in eachnode(dg)
                #Trixi.@autoinfiltrate
                u[5, ii, j, element] = u[5, ii, j, element] + derivative_dhat[ii,i] * u_node[2]
            end
            for jj in eachnode(dg)
                u[6, i, jj, element] = u[6, i, jj, element] + derivative_dhat[jj,j] * u_node[3]
            end
        end
    end

    return nothing
end

# Geometry of the avalanche track: an inclined plane with inclination angle `ζ_0` for x <= 17.5,
# a linear transition zone for 17.5 < x < 21.5 and a horizontal run-out zone for x >= 21.5.
# Returns the inclination angle `ζ` and the curvature `κ = -∂ζ/∂x` of the track.
function track_geometry(x)
    ζ_0 = 35 / 180 * pi
    x_start = 17.5
    x_end = 21.5

    if x[1] <= x_start
        return ζ_0, zero(ζ_0)
    elseif x[1] < x_end
        return ζ_0 * (1 - (x[1] - x_start) / (x_end - x_start)), ζ_0 / (x_end - x_start)
    else
        return zero(ζ_0), zero(ζ_0)
    end
end

# Granular mass released from a hemispherical cap with radius r_0 = 1.85 centered at
# (x_0, y_0) = (4, 0), with ζ_0 = 35°, φ = δ = 30° and ϵ = 1, following Section 4.5 of
# - Min Wang and Xiaohua Zhang (2022)
#   A High-Order WENO Scheme Based on Different Numerical Fluxes for the Savage-Hutter Equations
#   [DOI: 10.3390/math10091482](https://doi.org/10.3390/math10091482)
# There, the domain in y-direction is [-7, 7]. The setup originally goes back to
# - Yongqi Wang, Kolumban Hutter and Shiva P. Pudasaini (2004)
#   The Savage-Hutter theory: A system of partial differential equations for avalanche flows of
#   snow, debris, and mud
#   ZAMM - Journal of Applied Mathematics and Mechanics 84(8), 507-527
function initial_condition_dam_break(x, t, equations::SavageHutterEquations2D)
    ζ, _ = track_geometry(x)

    if (x[1]-4)^2+x[2]^2 < 1.85^2
        h = sqrt(1.85^2 - (x[1]-4)^2 - x[2]^2)
    else
        h = 0.0
    end

    v1 = 0.0
    v2 = 0.0
    dv1 = 0.0
    dv2 = 0.0

    h = max(h, equations.threshold_limiter)
    return prim2cons(SVector(h, v1, v2, ζ, dv1, dv2), equations)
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

coordinates_min = (0.0, -15.0)
coordinates_max = (30.0, 15.0)

mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 6,
                periodicity = false)

# create the semi discretization object
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver, boundary_conditions = boundary_condition, source_terms = SourceTermSavageHutter(x -> track_geometry(x)[2]))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 24.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                     save_analysis = false)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(dt = 1.0,
                                     save_initial_solution = true,
                                     save_final_solution = true)

stepsize_callback = StepsizeCallback(cfl = 0.3)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback, save_solution, stepsize_callback)

stage_limiter! = PositivityPreservingLimiterShallowWater(variables = (Trixi.waterheight,))

function stage_callbacks(u_ode, integrator, semi, t)
    stage_limiter!(u_ode, integrator, semi, t)
    gradient_callback(u_ode, integrator, semi, t)
    return nothing
end
###############################################################################
# run the simulation

sol = solve(ode, SSPRK43(stage_limiter! = stage_callbacks); dt=0.0001,
            ode_default_options()..., callback = callbacks, adaptive=false);

summary_callback() # print the timer summary
