function dydt = alsomitra_glider_dynamics(y, u)
    % ALSOMITRA_GLIDER_DYNAMICS 6-DOF nonlinear aerodynamic plate model
    % Evaluates continuous flight dynamics of the Alsomitra macrocarpa seed glider.
    %
    % States:
    %   y(1) = v_xp  : chordwise dimensionless velocity
    %   y(2) = v_yp  : normal dimensionless velocity
    %   y(3) = omega : pitch rate (dtheta/dt)
    %   y(4) = theta : pitch angle (rad)
    %   y(5) = x_    : horizontal position
    %   y(6) = y_    : vertical position (altitude)
    %
    % Inputs:
    %   u(1) = e_x   : center-of-gravity displacement (actuator control)

    p_aero = [5.18218452125279, 0.807506506794260, 0.105977518471870, ...
              4.93681162104530, 1.49958010664229, 0.238565281050545, ...
              2.85289007725274, 0.368933365279324, 1.73001889433847];

    v_xp  = y(1);
    v_yp  = y(2);
    omega = y(3);
    theta = y(4);
    x_    = y(5);
    y_    = y(6);

    p = [0.07; 3.175e-4; 1.225; 0.03375; 5.0e-4; 0.1745];
    l     = p(1);
    m     = p(2);
    rho_f = p(3);
    a     = p(4);
    b     = p(5);
    s     = p(6);

    rho_s = m / (pi * a * b);

    C_L1     = p_aero(1);
    C_L2     = p_aero(2);
    C_D0     = p_aero(3);
    C_D1     = p_aero(4);
    C_D_pi_2 = p_aero(5);
    C_0_CP   = p_aero(6);
    C_1_CP   = p_aero(7);
    C_2_CP   = p_aero(8);
    C_R      = p_aero(9);
    e_x      = u(1);

    m_prime = 4 * m / (pi * rho_f * l * l * s);
    gamma   = rho_f / (rho_s - rho_f);
    alpha   = atan(v_yp / v_xp); 

    % Stall transition function
    alpha0  = deg2rad(14);
    delta   = deg2rad(6);
    Falpha2 = (1 - tanh((-alpha - alpha0) / delta)) / 2;

    C_Lalpha2 = Falpha2 * C_L1 * sin(-alpha) + (1 - Falpha2) * C_L2 * sin(2 * -alpha);
    C_Lalpha  = -C_Lalpha2;

    % Stalled drag is sin(alpha)^2, as in Colin's nondimfreelyfallingplate3.m (the model
    % behind his PID flights, Training_Data_680.csv); this file had sin(alpha^2).
    C_Dalpha      = Falpha2 * (C_D0 + C_D1 * sin(alpha^2)) + (1 - Falpha2) * C_D_pi_2 * sin(alpha)^2;
    l_CP_alpha_l2 = Falpha2 * (C_0_CP - C_1_CP * alpha^2) + (1 - Falpha2) * C_2_CP * (1 + alpha / (pi / 2));
    epsilon_alpha = l_CP_alpha_l2;

    % Relative velocity
    vel_norm = sqrt(v_xp^2 + (v_yp - omega * e_x)^2);

    L_Txy = (2 / pi) * C_Lalpha * vel_norm;
    L_Tx  = L_Txy * (v_yp - omega * e_x);
    L_Ty  = L_Txy * (-v_xp);

    L_Rxy = (-2 / pi) * C_R * omega;
    L_Rx  = L_Rxy * (v_yp - omega * e_x);
    L_Ry  = L_Rxy * (-v_xp);

    D_xy = (-2 / pi) * C_Dalpha * vel_norm;
    D_x  = D_xy * v_xp;
    D_y  = D_xy * (v_yp - omega * e_x);

    e_xplus  = (2 * e_x + 1)^4 + (2 * e_x - 1)^4;
    e_xminus = (2 * e_x + 1)^4 - (2 * e_x - 1)^4;
    plus_minus = e_xplus + e_xminus;

    Inertia = (m * (a^2 + b^2) / (rho_f * l^4)) + 1/32 + e_x^2;

    domegadt = ((-C_D_pi_2 / (32 * pi)) * omega * sqrt(omega^2 + 1e-5) * plus_minus + ...
                ((L_Ty + D_y) * (epsilon_alpha - e_x)) - gamma * e_x * cos(theta)) / Inertia;

    dv_xpdt = (1 / m_prime) * ((m_prime + 1) * omega * v_yp - e_x * omega^2 + (L_Tx + L_Rx) + D_x - sin(theta)); 
    dv_ypdt = (1 / (m_prime + 1)) * (-m_prime * omega * v_xp + domegadt * e_x + (L_Ty + L_Ry) + D_y - cos(theta));
    dthetadt = omega; 
    dx_dt    = v_xp * cos(theta) - v_yp * sin(theta);
    dy_dt    = v_xp * sin(theta) + v_yp * cos(theta);

    dydt = [dv_xpdt; dv_ypdt; domegadt; dthetadt; dx_dt; dy_dt];
end
