static bool validate_womd_roles(const Drive *env) {
    if (!env->has_womd_identity) {
        fprintf(stderr, "[ERROR] -> Missing WOMDID01 in %s; reconvert the original WOMD TFRecord.\n", env->scenario_id);
        return false;
    }
    int sdc = env->womd_sdc_idx;
    if (env->scenario_id[0] == '\0' || env->simulation_mode != SIMULATION_MODE_REPLAY || sdc < 0 || sdc >= env->num_total_agents
        || env->womd_sdc_track_index < 0 || env->num_policy_agents < 1
        || env->init_step < 0 || env->init_step >= env->scenario_length || env->scenario_length >= env->log_length
        || !isfinite(env->log_dt) || env->log_dt <= 0 || !isfinite(env->dt) || env->dt <= 0
        || fabsf(env->log_dt - env->dt) > 0.0001f
        || (env->goal_source != GOAL_SOURCE_GT && env->goal_source != GOAL_SOURCE_GT_MAP)) {
        fprintf(stderr, "Invalid WOMD roles, timebase, or goal source for scenario %s\n", env->scenario_id);
        return false;
    }
    for (int i = 0; i < env->num_total_agents; i++) {
        if (env->agents[i].trajectory_size != env->log_length) {
            fprintf(stderr, "WOMD track %d has a different frame count in scenario %s\n", i, env->scenario_id);
            return false;
        }
    }
    for (int i = 0; i < env->num_traffic_elements; i++) {
        const TrafficControlElement *traffic = &env->traffic_elements[i];
        if (traffic->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT && traffic->state_size != env->log_length) {
            fprintf(stderr, "WOMD signal %d has a different frame count in scenario %s\n", i, env->scenario_id);
            return false;
        }
    }
    if (env->agents[sdc].type != VEHICLE || env->agents[sdc].log_valid[env->init_step] != 1) {
        fprintf(stderr, "WOMD SDC %d is not a valid vehicle at frame %d in scenario %s\n",
                env->womd_sdc_track_index, env->init_step, env->scenario_id);
        return false;
    }
    return true;
}

static bool womd_policy_candidate(const Agent *agent, int frame) {
    if (agent->type != VEHICLE || agent->mark_as_expert) {
        return false;
    }
    int last = agent->trajectory_size - 1;
    while (last > frame && agent->log_valid[last] != 1) {
        last--;
    }
    return hypotf(agent->log_trajectory_x[last] - agent->log_trajectory_x[frame],
                  agent->log_trajectory_y[last] - agent->log_trajectory_y[frame]) >= WOMD_MIN_POLICY_GOAL_DISTANCE_M;
}

static bool set_womd_roles(Drive *env) {
    int count = env->num_total_agents;
    int sdc = env->womd_sdc_idx;
    bool human_replay = env->control_mode == CONTROL_MODE_HUMAN_REPLAY;
    int limit = human_replay ? 1 : env->num_policy_agents;
    if (env->num_controllable_agents > 0 && limit > env->num_controllable_agents) {
        limit = env->num_controllable_agents;
    }
    env->active_agent_indices = malloc(count * sizeof(int));
    env->static_agent_indices = malloc(count * sizeof(int));
    env->expert_static_agent_indices = malloc(count * sizeof(int));

    if (!env->active_agent_indices || !env->static_agent_indices || !env->expert_static_agent_indices) {
        return false;
    }
    env->active_agent_indices[env->active_agent_count++] = sdc;
    env->agents[sdc].active_agent = 1;
    env->agents[sdc].controller = CONTROLLER_POLICY;
    for (int i = 0; i < count; i++) {
        Agent *agent = &env->agents[i];
        invalidate_agent(agent);
        if (i == sdc || agent->log_valid[env->init_step] != 1
            || (env->init_mode != INIT_MODE_CREATE_ALL_VALID && agent->type != VEHICLE)) {
            continue;
        }
        if (env->active_agent_count < limit && womd_policy_candidate(agent, env->init_step)) {
            agent->active_agent = 1;
            agent->controller = CONTROLLER_POLICY;
            env->active_agent_indices[env->active_agent_count++] = i;
            continue;
        }
        int controller = agent->type == VEHICLE ? env->non_sdc_controller : env->non_vehicle_controller;
        if (human_replay || (env->replay_expert_agents && agent->mark_as_expert)) {
            controller = CONTROLLER_REPLAY;
        } else if (controller == CONTROLLER_POLICY) {
            controller = CONTROLLER_STATIC;
        }
        agent->controller = controller;
        env->static_agent_indices[env->static_agent_count++] = i;
        if (controller == CONTROLLER_REPLAY) {
            env->expert_static_agent_indices[env->expert_static_agent_count++] = i;
        }
    }
    env->num_agents = env->active_agent_count + env->static_agent_count;
    return true;
}
