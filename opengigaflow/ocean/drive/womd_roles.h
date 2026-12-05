static bool validate_womd_roles(const Drive *env) {
    if (!env->has_womd_identity) {
        fprintf(stderr, "[ERROR] -> Missing WOMDID01 in %s; reconvert the original WOMD TFRecord.\n", env->scenario_id);
        return false;
    }
    int sdc = env->womd_sdc_idx;
    if (env->scenario_id[0] == '\0' || env->simulation_mode != SIMULATION_MODE_REPLAY || sdc < 0 || sdc >= env->num_total_agents
        || env->womd_sdc_track_index < 0 || env->num_policy_agents < 1
        || env->init_step < 0 || env->init_step >= env->scenario_length || env->scenario_length >= env->log_length
        || env->policy_selection_start_frame < 0
        || env->policy_selection_end_frame < env->policy_selection_start_frame
        || env->policy_selection_end_frame >= env->scenario_length
        || !isfinite(env->policy_min_goal_distance_m) || env->policy_min_goal_distance_m < 0.0f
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

static float womd_policy_goal_distance(const Agent *agent, int start_frame, int end_frame, bool *eligible) {
    *eligible = false;
    if (agent->type != VEHICLE || agent->mark_as_expert) {
        return 0.0f;
    }
    if (end_frame >= agent->trajectory_size) {
        end_frame = agent->trajectory_size - 1;
    }
    int first_valid = -1;
    for (int frame = start_frame; frame <= end_frame; frame++) {
        if (agent->log_valid[frame] == 1) {
            first_valid = frame;
            break;
        }
    }
    if (first_valid < 0) {
        return 0.0f;
    }
    *eligible = true;
    int last_valid = agent->trajectory_size - 1;
    while (last_valid > first_valid && agent->log_valid[last_valid] != 1) {
        last_valid--;
    }
    return hypotf(agent->log_trajectory_x[last_valid] - agent->log_trajectory_x[first_valid],
                  agent->log_trajectory_y[last_valid] - agent->log_trajectory_y[first_valid]);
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
    bool *selected = calloc(count, sizeof(bool));
    float *goal_distance = calloc(count, sizeof(float));
    bool *eligible = calloc(count, sizeof(bool));

    if (!env->active_agent_indices || !env->static_agent_indices || !env->expert_static_agent_indices
        || !selected || !goal_distance || !eligible) {
        free(selected);
        free(goal_distance);
        free(eligible);
        return false;
    }
    env->active_agent_indices[env->active_agent_count++] = sdc;
    selected[sdc] = true;
    env->agents[sdc].active_agent = 1;
    // Opt in to rule-only visualization without changing normal policy training.
    bool rule_only = !human_replay
        && (env->sdc_controller == CONTROLLER_IDM || env->sdc_controller == CONTROLLER_PDM)
        && (env->non_sdc_controller == CONTROLLER_IDM || env->non_sdc_controller == CONTROLLER_PDM);
    env->agents[sdc].controller = rule_only ? env->sdc_controller : CONTROLLER_POLICY;

    if (!human_replay) {
        for (int i = 0; i < count; i++) {
            if (i == sdc) {
                continue;
            }
            goal_distance[i] = womd_policy_goal_distance(
                &env->agents[i],
                env->policy_selection_start_frame,
                env->policy_selection_end_frame,
                &eligible[i]
            );
        }
        // First select vehicles meeting the configured goal-displacement target, then fill by longest distance.
        for (int pass = 0; pass < 2 && env->active_agent_count < limit; pass++) {
            while (env->active_agent_count < limit) {
                int best = -1;
                for (int i = 0; i < count; i++) {
                    if (selected[i] || !eligible[i]) {
                        continue;
                    }
                    bool meets_target = goal_distance[i] >= env->policy_min_goal_distance_m;
                    if ((pass == 0) != meets_target) {
                        continue;
                    }
                    if (best < 0 || goal_distance[i] > goal_distance[best]
                        || (goal_distance[i] == goal_distance[best] && i < best)) {
                        best = i;
                    }
                }
                if (best < 0) {
                    break;
                }
                Agent *agent = &env->agents[best];
                selected[best] = true;
                agent->active_agent = 1;
                agent->controller = rule_only ? env->non_sdc_controller : CONTROLLER_POLICY;
                env->active_agent_indices[env->active_agent_count++] = best;
            }
        }
    }

    for (int i = 0; i < count; i++) {
        Agent *agent = &env->agents[i];
        invalidate_agent(agent);
        if (i == sdc || selected[i]) {
            continue;
        }
        bool has_logged_state = false;
        for (int frame = 0; frame < agent->trajectory_size; frame++) {
            if (agent->log_valid[frame] == 1) {
                has_logged_state = true;
                break;
            }
        }
        if (!has_logged_state || (env->init_mode != INIT_MODE_CREATE_ALL_VALID && agent->type != VEHICLE)) {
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
    free(selected);
    free(goal_distance);
    free(eligible);
    return true;
}
