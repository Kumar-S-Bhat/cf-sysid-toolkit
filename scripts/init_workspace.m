% Initialize 6DOF Simulation Workspace
% Sets up all parameters, initial conditions, and constants

clear; clc; close all;

fprintf('========================================\n');
fprintf('6DOF DRONE SIMULATION\n');
fprintf('========================================\n\n');

% Drone Parameters
drone.mass = 29*1e-3;                  % kg
drone.Ixx  = 1.6571*1e-5;              % kg*m^2 (roll inertia)
drone.Iyy  = 1.6571*1e-5;              % kg*m^2 (pitch inertia)
drone.Izz  = 2.92*1e-5;                % kg*m^2 (yaw inertia)

drone.kF = 0.011477;                   % N·(rad/s)⁻² (thrust coefficient)
drone.kM = 7.85e-5;                    % N·m/V² (torque coefficient)
drone.kQ = drone.kM/drone.kF;          % m·(rad/s)²

drone.side      = 0.05665;             % m (side moment arm)


% Inertia matrix (will be used by 6DOF block)
drone.I = diag([drone.Ixx, drone.Iyy, drone.Izz]);

% Drag coefficient [N·s/m] for small quadrotors
drone.Cdx = 0;
drone.Cdy = 0;
drone.Cdz = 0.02;
drone.Cd = diag([drone.Cdx,drone.Cdy,drone.Cdz]);

% Load Data
drone_log = readtable('data\kF_ident_20260424_175837.csv');

% Timeseries for FlighGear Visualization
log_time = (drone_log.Timestamp - drone_log.Timestamp(1))*1e-3;

pwm_norm = [drone_log.motor_m1, drone_log.motor_m2, ...
            drone_log.motor_m3, drone_log.motor_m4]/65535;
u_voltage = drone_log.pm_vbat .* pwm_norm;

voltage.M1 = timeseries(u_voltage(:,1), log_time);
voltage.M2 = timeseries(u_voltage(:,2), log_time);
voltage.M3 = timeseries(u_voltage(:,3), log_time);
voltage.M4 = timeseries(u_voltage(:,4), log_time);

% Simulation Parameters
sim_params.duration = 30;                % s (simulation time)

% Display Summary
fprintf('\n✓ Workspace initialized successfully\n');

% Plot u_voltage vs time
plot(log_time,u_voltage)
title('u_{voltage} vs time')
xlabel('time'); ylabel('u_{voltage}');
legend('M1','M2','M3','M4');

% State Vector: [x y z u v w q1 q2 q3 q4 p q r]
% x, y, z        : NED position (m, down is positive)
% u, v, w        : Body-frame velocities (m/s)
% q1,q2,q3,q4    : Unit Attitude Quaternion 
% p, q, r        : Body angular rates (rad/s)