# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

#= TODO:
- It is a remaining question how to assign K properly. What is a good way to evalute du/dx?
    -> We can compute the gradients with Du?
- What variables do we store? b, ζ, v_x? Should we prescribe ζ, v_x or compute them? 
      -> Typically ζ is always given directly, so it's not necessary to presrcibe b, but would be
        nice to have it for plotting.
- Not well-balanced currently. Especially with RK steps this is difficult. Also might require HR.
- Decision: Curvilinear vs Cartesian coordinates? Include curvature?
- How to define K in 2D. Most formulations assume x -> main direction of flow.
=#

@doc raw"""
    SavageHutterEquations2D(; gravity, H0 = zero(gravity), ϵ, φ, δ,
                            threshold_limiter = nothing, threshold_wet = nothing,
                            threshold_partially_wet = nothing,
                            threshold_desingularization = nothing)

Savage-Hutter equations for the gravity-driven flow of cohesionless granular avalanches
in two space dimensions. In the dimensionless, conservative form of Li and Zhang (2019)
the equations are given by
```math
\begin{aligned}
  \frac{\partial h}{\partial t} + \frac{\partial}{\partial x}(h v_1)
  + \frac{\partial}{\partial y}(h v_2) &= 0 \\
  \frac{\partial}{\partial t}(h v_1) + \frac{\partial}{\partial x}\left(h v_1^2 + \frac{\beta_x}{2}h^2\right)
  + \frac{\partial}{\partial y}(h v_1 v_2) &= h s_x \\
  \frac{\partial}{\partial t}(h v_2) + \frac{\partial}{\partial x}(h v_1 v_2)
  + \frac{\partial}{\partial y}\left(h v_2^2 + \frac{\beta_y}{2}h^2\right) &= h s_y
\end{aligned}
```
with ``\beta_{x} = \epsilon \cos\zeta K_{x}`` and ``\beta_{y} = \epsilon \cos\zeta K_{y}``.
The unknown quantities are the avalanche thickness ``h`` (measured normal to the bed) and the
downslope and cross-slope velocities ``v_1`` and ``v_2``. The downslope coordinate ``x`` is the
arc length along the avalanche track, ``\zeta(x)`` is the local inclination angle of the track,
``\kappa = -\partial \zeta / \partial x`` its curvature and ``\epsilon`` the aspect ratio of the
characteristic thickness to the characteristic length of the avalanche. The source terms read
```math
\begin{aligned}
  s_x &= \sin\zeta - \frac{v_1}{\|\boldsymbol{v}\|} \tan\delta \max\left(0, \cos\zeta + \kappa v_1^2\right), \\
  s_y &= - \frac{v_2}{\|\boldsymbol{v}\|} \tan\delta \max\left(0, \cos\zeta + \kappa v_1^2\right).
\end{aligned}
```

The granular material is modeled as a Mohr-Coulomb material with internal friction angle ``\varphi``
and basal friction angle ``\delta``. The earth pressure coefficients switch between an
active (expanding flow) and a passive (contracting flow) state in each direction
```math
\begin{aligned}
  K_{x} &= \begin{cases}
    K_{x,act}, & \partial v_1 / \partial x \ge 0, \\
    K_{x,pass}, & \partial v_1 / \partial x < 0,
  \end{cases}
  &K_{x,act/pass} &= 2 \sec^2\varphi \left(1 \mp \sqrt{1 - \cos^2\varphi \sec^2\delta}\right) - 1, \\
  K_{y} &= \begin{cases}
    K_{y,act}, & \partial v_2 / \partial y \ge 0, \\
    K_{y,pass}, & \partial v_2 / \partial y < 0,
  \end{cases}
  &K_{y,act/pass} &= \frac{1}{2}\left(K_x + 1 \mp \sqrt{(K_x - 1)^2 + 4 \tan^2\delta}\right).
\end{aligned}
```

In addition to the unknowns, the inclination angle ``\zeta`` and the velocity gradients
``\partial v_1 / \partial x`` and ``\partial v_2 / \partial y`` are stored as auxiliary variables
in the solution vector `u`. These variables have no flux and are not limited. The velocity gradients
must be updated by the user, e.g., in a stage callback, to select the correct earth pressure
coefficients. The source terms are provided by [`SourceTermSavageHutter`](@ref), which takes
the curvature ``\kappa(x)`` of the avalanche track as a function.

The thresholds `threshold_limiter`, `threshold_wet`, `threshold_partially_wet` and
`threshold_desingularization` have the same meaning as for the [`ShallowWaterEquations2D`](@ref).
In particular, [`PositivityPreservingLimiterShallowWater`](@ref) applies a velocity desingularization
after limiting the avalanche thickness. For `Float64` no threshold needs to be passed. For other
number formats `threshold_partially_wet` and `threshold_desingularization` must be provided.

!!! warning "Experimental code"
    This is an experimental feature and may change in future releases.

References for the Savage-Hutter equations and the notation used here:
- Stuart B. Savage, Kolumban Hutter (1989)
  The motion of a finite mass of granular material down a rough incline
  [DOI: 10.1017/S0022112089000340](https://doi.org/10.1017/S0022112089000340)
- J. M. N. T. Gray, M. Wieland, K. Hutter (1999)
  Gravity-driven free surface flow of granular avalanches over complex basal topography
  [DOI: 10.1098/rspa.1999.0383](https://doi.org/10.1098/rspa.1999.0383)
- Ruo Li, Xiaohua Zhang (2019)
  A finite volume scheme for Savage-Hutter equations on unstructured grids
  [arXiv: 1906.02937](https://arxiv.org/abs/1906.02937)
"""
struct SavageHutterEquations2D{RealT <: Real} <:
       Trixi.AbstractShallowWaterEquations{2, 6}
    gravity::RealT # gravitational constant
    H0::RealT      # constant "lake-at-rest" total water height
    ϵ::RealT    # L / H aspect ratio of characteristic thickness H to longitudinal extent L
    φ::RealT    # internal friction angle of granular material
    δ::RealT    # friction angle between avalanche and base
    # `threshold_limiter` used in `PositivityPreservingLimiterShallowWater` on water height,
    # as a (small) shift on the initial condition and cutoff before the next time step.
    # Default is 500*eps() which in double precision is ≈1e-13.
    threshold_limiter::RealT
    # `threshold_wet` applied on water height to define when the flow is "wet"
    # before calculating the numerical flux.
    # Default is 5*eps() which in double precision is ≈1e-15.
    threshold_wet::RealT
    # `threshold_partially_wet` used in `IndicatorHennemannGassnerShallowWater` on the water height 
    # to define "partially wet" elements. Those elements are calculated with a pure FV method to 
    # ensure well-balancedness. Default in double precision is 1e-4. 
    threshold_partially_wet::RealT
    # `threshold_desingularization` used in the velocity desingularization procedure, to avoid
    # division by small numbers. Default in double precision is 1e-10.
    threshold_desingularization::RealT
end

# Allow for flexibility to set the gravitational acceleration within an elixir depending on the
# application where `gravity=1.0` or `gravity=9.81` are common values.
# The reference total water height H0 defaults to 0.0 but is used for the "lake-at-rest"
# well-balancedness test cases.
# Strict default values for thresholds that performed well in many numerical experiments
function SavageHutterEquations2D(; gravity, H0 = zero(gravity), ϵ, φ, δ,
                                       threshold_limiter = nothing,
                                       threshold_wet = nothing,
                                       threshold_partially_wet = nothing,
                                       threshold_desingularization = nothing)
    T = promote_type(typeof(gravity), typeof(H0), typeof(ϵ), typeof(φ), typeof(δ))
    if threshold_limiter === nothing
        threshold_limiter = 500 * eps(T)
    end
    if threshold_wet === nothing
        threshold_wet = 5 * eps(T)
    end
    if threshold_partially_wet === nothing
        threshold_partially_wet = default_threshold_partially_wet(T)
    end
    if threshold_desingularization === nothing
        threshold_desingularization = default_threshold_desingularization(T)
    end
    # Construct the standard SWE for dispatch. Even though the `basic_swe` already store the 
    # gravity constant and the total water height, we store an extra copy in 
    # `SavageHutterEquations2D` for convenience.

    SavageHutterEquations2D(gravity, H0, ϵ, φ, δ, threshold_limiter,
                                  threshold_wet, threshold_partially_wet,
                                  threshold_desingularization)
end

Trixi.have_nonconservative_terms(::SavageHutterEquations2D) = False()

function Trixi.varnames(::typeof(cons2cons), ::SavageHutterEquations2D)
    ("h", "h_v1", "h_v2", "ζ", "dv1", "dv2")
end
# Note, we use the total water height, H = h + b, as the first primitive variable for easier
# visualization and setting initial conditions
function Trixi.varnames(::typeof(cons2prim), ::SavageHutterEquations2D)
    ("H", "v1", "v2", "ζ", "dv1", "dv2")
end


"""
    boundary_condition_slip_wall(u_inner, orientation_or_normal, x, t, surface_flux_function,
                                  equations::SavageHutterEquations2D)

Create a boundary state by reflecting the normal velocity component and keep
the tangential velocity component unchanged. The boundary water height is taken from
the internal value.

For details see Section 9.2.5 of the book:
- Eleuterio F. Toro (2001)
  Shock-Capturing Methods for Free-Surface Shallow Flows
  1st edition
  ISBN 0471987662
"""
@inline function Trixi.boundary_condition_slip_wall(u_inner, orientation,
                                                    direction,
                                                    x, t,
                                                    surface_flux_function,
                                                    equations::SavageHutterEquations2D)
    ## get the appropriate normal vector from the orientation
    if orientation == 1
        u_boundary = SVector(u_inner[1], -u_inner[2], u_inner[3], u_inner[4], u_inner[5], u_inner[6])
    else # orientation == 2
        u_boundary = SVector(u_inner[1], u_inner[2], -u_inner[3], u_inner[4], u_inner[5], u_inner[6])
    end

    # Calculate boundary flux
    if iseven(direction) # u_inner is "left" of boundary, u_boundary is "right" of boundary
        flux = surface_flux_function(u_inner, u_boundary, orientation, equations)
    else # u_boundary is "left" of boundary, u_inner is "right" of boundary
        flux = surface_flux_function(u_boundary, u_inner, orientation, equations)
    end

    return flux
end

# Active and passive earth pressure coefficient in x-direction, depending on whether the flow
# is expanding (`dv1 >= 0`) or contracting (`dv1 < 0`)
@inline function earth_pressure_coefficient_x(dv1, equations::SavageHutterEquations2D)
    (; φ, δ) = equations
    # TODO: The argument of the square root sometimes becomes slightly negative
    # even though it should be zero!
    root = sqrt(max(0, 1 - cos(φ)^2 * sec(δ)^2))
    if dv1 >= 0
        return 2 * sec(φ)^2 * (1 - root) - 1
    else
        return 2 * sec(φ)^2 * (1 + root) - 1
    end
end

# Active and passive earth pressure coefficient in y-direction, depending on the coefficient
# `K1` in x-direction and whether the flow is expanding (`dv2 >= 0`) or contracting (`dv2 < 0`)
@inline function earth_pressure_coefficient_y(K1, dv2, equations::SavageHutterEquations2D)
    root = sqrt((K1 - 1)^2 + 4 * tan(equations.δ)^2)
    if dv2 >= 0
        return 0.5f0 * (K1 + 1 - root)
    else
        return 0.5f0 * (K1 + 1 + root)
    end
end

# Calculate 2D flux for a single point
# Note, the auxiliary variables `ζ`, `dv1` and `dv2` have no flux
@inline function Trixi.flux(u, orientation::Integer, equations::SavageHutterEquations2D)
    h, h_v1, h_v2, ζ, dv1, dv2 = u
    v1, v2 = velocity(u, equations)

    if orientation == 1
        K1 = earth_pressure_coefficient_x(dv1, equations)
        β1 = equations.ϵ * cos(ζ) * K1
        f1 = h_v1
        f2 = h_v1 * v1 + 0.5f0 * β1 * h^2
        f3 = h_v1 * v2
    else
        K1 = earth_pressure_coefficient_x(dv1, equations)
        K2 = earth_pressure_coefficient_y(K1, dv2, equations)
        β2 = equations.ϵ * cos(ζ) * K2
        f1 = h_v2
        f2 = h_v2 * v1
        f3 = h_v2 * v2 + 0.5f0 * β2 * h^2
    end

    z = zero(eltype(u))
    return SVector(f1, f2, f3, z, z, z)
end

# Specialized `DissipationLocalLaxFriedrichs` to avoid spurious dissipation in the bottom topography
@inline function (dissipation::DissipationLocalLaxFriedrichs)(u_ll, u_rr,
                                                              orientation_or_normal_direction,
                                                              equations::SavageHutterEquations2D)
    λ = dissipation.max_abs_speed(u_ll, u_rr, orientation_or_normal_direction,
                                    equations)
    diss = -0.5 * λ * (u_rr - u_ll)
    return SVector(diss[1], diss[2], diss[3], zero(eltype(u_ll)), zero(eltype(u_ll)), zero(eltype(u_ll)))
end

# Do the speed estimate require changes?
@inline function Trixi.max_abs_speeds(u, equations::SavageHutterEquations2D)
    h = waterheight(u, equations)
    v1, v2 = velocity(u, equations)
    ζ = u[4]
    dv1 = u[5]
    dv2 = u[6]

    K1 = earth_pressure_coefficient_x(dv1, equations)
    K2 = earth_pressure_coefficient_y(K1, dv2, equations)


    β1 = equations.ϵ * cos(ζ) * K1
    β2 = equations.ϵ * cos(ζ) * K2  

    c1 = sqrt(β1 * h)
    c2 = sqrt(β2 * h)

    return (abs(v1) + c1, abs(v2) + c2)
end

# Calculate estimates for minimum and maximum wave speeds for HLL-type fluxes
@inline function Trixi.max_abs_speed_naive(u_ll, u_rr, orientation::Integer,
                                           equations::SavageHutterEquations2D)
    h_ll, _, _, ζ_ll, dv1_ll, dv2_ll = u_ll
    h_rr, _, _, ζ_rr, dv1_rr, dv2_rr = u_rr
    v1_ll, v2_ll = velocity(u_ll, equations)
    v1_rr, v2_rr = velocity(u_rr, equations)

    # Active and passive earth pressure coefficients on the left and right, depending on
    # whether the flow is contracting or expanding, consistent with `Trixi.flux`
    K1_ll = earth_pressure_coefficient_x(dv1_ll, equations)
    K1_rr = earth_pressure_coefficient_x(dv1_rr, equations)
    K2_ll = earth_pressure_coefficient_y(K1_ll, dv2_ll, equations)
    K2_rr = earth_pressure_coefficient_y(K1_rr, dv2_rr, equations)

    β1_ll = equations.ϵ * cos(ζ_ll) * K1_ll
    β1_rr = equations.ϵ * cos(ζ_rr) * K1_rr
    β2_ll = equations.ϵ * cos(ζ_ll) * K2_ll
    β2_rr = equations.ϵ * cos(ζ_rr) * K2_rr

    c1_ll = sqrt(β1_ll * h_ll)
    c1_rr = sqrt(β1_rr * h_rr)
    c2_ll = sqrt(β2_ll * h_ll)
    c2_rr = sqrt(β2_rr * h_rr)

    return max(max(abs(v1_ll), abs(v1_rr)) + max(c1_ll, c1_rr),
               max(abs(v2_ll), abs(v2_rr)) + max(c2_ll, c2_rr))
end

@inline function (source::SourceTermSavageHutter)(u, x, t,
                                                  equations::SavageHutterEquations2D)
    h, h_v1, h_v2, ζ, _, _ = u
    (; δ, threshold_desingularization) = equations

    # Desingularized velocities to avoid division by small avalanche thicknesses
    h_sq = h^2 + max(h^2, threshold_desingularization)
    v1 = 2 * h * h_v1 / h_sq
    v2 = 2 * h * h_v2 / h_sq

    # Regularized velocity magnitude for the direction of the friction force
    v_norm = max(sqrt(v1^2 + v2^2), threshold_desingularization)

    κ = source.curvature(x)

    # Normal pressure at the base including the curvature of the track in downslope direction
    normal_pressure = max(0, cos(ζ) + κ * v1^2)

    # Gravitational driving force and Coulomb basal friction
    s_x = h * sin(ζ) - h * v1 / v_norm * tan(δ) * normal_pressure
    s_y = -h * v2 / v_norm * tan(δ) * normal_pressure

    z = zero(eltype(u))
    return SVector(z, s_x, s_y, z, z, z)
end

# Helper function to extract the velocity vector from the conservative variables
@inline function Trixi.velocity(u, equations::SavageHutterEquations2D)
    h, h_v1, h_v2, _, _, _ = u

    v1 = h_v1 / h
    v2 = h_v2 / h
    
    return v1, v2
end

# TODO: not sure what to output as prim
# Convert conservative variables to primitive
@inline function Trixi.cons2prim(u, equations::SavageHutterEquations2D)
    h, _, _, ζ, dv1, dv2 = u

    v1, v2 = velocity(u, equations)
    return SVector(h, v1, v2, ζ, dv1, dv2)
end

# TODO: this is only a placeholder
# Convert conservative variables to entropy
# Note, only the first two are the entropy variables, the third entry still
# just carries the bottom topography values for convenience
@inline function Trixi.cons2entropy(u, equations::SavageHutterEquations2D)
    h, h_v1, h_v2, _, _, _ = u

    v1, v2 = velocity(u, equations)

    w1 = equations.gravity * (h) - 0.5 * v1^2
    w2 = v1

    return SVector(w1, w2, w2, w2, w2, w2)
end

# Convert primitive to conservative variables
@inline function Trixi.prim2cons(prim, equations::SavageHutterEquations2D)
    h, v1, v2, ζ, dv1, dv2 = prim

    h_v1 = h * v1
    h_v2 = h * v2

    return SVector(h, h_v1, h_v2, ζ, dv1, dv2)
end

@inline function Trixi.waterheight(u, equations::SavageHutterEquations2D)
    return u[1]
end

@inline function Trixi.waterheight_pressure(u, equations::SavageHutterEquations2D)
    return 0.5*u[1]^3
end


end # @muladd
