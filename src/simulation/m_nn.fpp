!>
!! @file
!! @brief Contains module m_nn

#:include 'macros.fpp'
#:include 'nn.fpp'

#:set NS = NN_N_STATE
#:set NPO = NN_N_OUT - NN_N_STATE

!> Cell (j, k, l)'s model inputs into nn_x(1:q): variables nn_in_idx over the stencil, by variable, then z, y, x offset (x fastest)
#:def nn_gather()
    q = 0
    $:GPU_LOOP(parallelism='[seq]')
    do i = 1, ${NN_N_VAR}$
        $:GPU_LOOP(parallelism='[seq]')
        do dl = -${NN_RZ}$, ${NN_RZ}$
            $:GPU_LOOP(parallelism='[seq]')
            do dk = -${NN_RY}$, ${NN_RY}$
                $:GPU_LOOP(parallelism='[seq]')
                do dj = -${NN_RX}$, ${NN_RX}$
                    q = q + 1
                    nn_x(q) = q_prim_vf(nn_in_idx(i))%sf(j + dj, k + dk, l + dl)
                end do
            end do
        end do
    end do
#:enddef

!> @brief Models compiled in through roseNNa, as a source term (nn_source) or the CSF curvature (nn_curvature); see the nn_*
!! parameters in docs/documentation/case.md. Empty without a model (NN_MODEL = False).
module m_nn

    #:if NN_MODEL
        use m_derived_types
        use m_global_parameters
        use m_mpi_common, only: s_prohibit_abort
        use nn_model, only: nn_infer

        implicit none

        private; public :: s_initialize_nn_module, s_finalize_nn_module, s_compute_nn_source, s_compute_nn_curvature

        integer, dimension(${NN_N_VAR}$) :: nn_in_idx   !< Primitive variables the model reads
        integer, dimension(${NPO}$)      :: nn_out_idx  !< Equations its outputs feed (nn_source)
        logical, dimension(${NPO}$)      :: nn_out_pos  !< Outputs limited to keep their conserved variable nonnegative
        $:GPU_DECLARE(create='[nn_in_idx, nn_out_idx, nn_out_pos]')

        #:if NS > 0
            !> Recurrent state per interior cell in two slots: every stage reads slot nn_cur, stage 1 writes the other
            real(wp), allocatable, dimension(:,:,:,:,:) :: nn_state
            $:GPU_DECLARE(create='[nn_state]')
            integer :: nn_cur = 1
        #:endif

    contains

        !> Set the model's variable indices, check them and the stencil against what the case file does not know, and zero the
        !! recurrent state.
        impure subroutine s_initialize_nn_module

            if (nn_curvature) then
                nn_in_idx = eqn_idx%c
                nn_out_idx = 0
                nn_out_pos = .false.
            else
                nn_in_idx = nn_in(1:${NN_N_VAR}$)
                nn_out_idx = nn_out(1:${NPO}$)
                nn_out_pos = nn_out_positive(1:${NPO}$)
                @:PROHIBIT(any(nn_in_idx > sys_size) .or. any(nn_out_idx > sys_size), &
                           & "nn_in and nn_out must be variable indices in 1..sys_size")
            end if
            @:PROHIBIT(${max(NN_RX, NN_RY, NN_RZ)}$ > buff_size, "nn_stencil must not exceed the ghost-cell buffer (buff_size)")
            $:GPU_UPDATE(device='[nn_in_idx, nn_out_idx, nn_out_pos]')
            #:if NS > 0
                @:ALLOCATE(nn_state(0:m_alloc, 0:n_alloc, 0:p_alloc, 1:${NS}$, 1:2))
                nn_state = 0._wp
                $:GPU_UPDATE(device='[nn_state]')
            #:endif

        end subroutine s_initialize_nn_module

        !> Release the recurrent state.
        impure subroutine s_finalize_nn_module

            #:if NS > 0
                @:DEALLOCATE(nn_state)
            #:endif

        end subroutine s_finalize_nn_module

        !> Add the model's outputs to the RHS in every interior cell, scaling a cell's outputs down where one flagged in nn_out_pos
        !! would overdraw its conserved variable within dt (an SSP Runge-Kutta stage is a forward-Euler step of at most dt).
        !! @param rhs_vf     Right-hand-side accumulator (inout)
        !! @param q_cons_vf  Conserved variables, for the positivity limit
        !! @param q_prim_vf  Primitive variables, the model's inputs
        !! @param bounds     Interior cell bounds
        !! @param stage      Runge-Kutta stage; stage 1 advances the recurrent state from the step's starting state
        subroutine s_compute_nn_source(rhs_vf, q_cons_vf, q_prim_vf, bounds, stage)

            type(scalar_field), dimension(sys_size), intent(inout) :: rhs_vf
            type(scalar_field), dimension(sys_size), intent(in)    :: q_cons_vf, q_prim_vf
            type(int_bounds_info), dimension(1:3), intent(in)      :: bounds
            integer, intent(in)                                    :: stage
            real(wp), dimension(${NN_N_IN}$)                       :: nn_x
            real(wp), dimension(${NN_N_OUT}$)                      :: nn_y
            real(wp)                                               :: theta
            integer                                                :: i, q, j, k, l, dj, dk, dl, cur

            cur = 1
            #:if NS > 0
                if (stage == 1) nn_cur = 3 - nn_cur  ! the slot the previous step's stage 1 wrote becomes current
                cur = nn_cur
            #:endif

            $:GPU_PARALLEL_LOOP(collapse=3, private='[i, q, j, k, l, dj, dk, dl, nn_x, nn_y, theta]', copyin='[bounds, cur, stage]')
            do l = bounds(3)%beg, bounds(3)%end
                do k = bounds(2)%beg, bounds(2)%end
                    do j = bounds(1)%beg, bounds(1)%end
                        $:nn_gather()
                        #:if NS > 0
                            $:GPU_LOOP(parallelism='[seq]')
                            do i = 1, ${NS}$
                                nn_x(q + i) = nn_state(j, k, l, i, cur)
                            end do
                        #:endif
                        call nn_infer(nn_x, nn_y)
                        theta = 1._wp
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NPO}$
                            if (nn_out_pos(i) .and. nn_y(i) < 0._wp) then
                                theta = min(theta, max(q_cons_vf(nn_out_idx(i))%sf(j, k, l), 0._wp)/(-dt*nn_y(i)))
                            end if
                        end do
                        $:GPU_LOOP(parallelism='[seq]')
                        do i = 1, ${NPO}$
                            rhs_vf(nn_out_idx(i))%sf(j, k, l) = rhs_vf(nn_out_idx(i))%sf(j, k, l) + theta*nn_y(i)
                        end do
                        #:if NS > 0
                            if (stage == 1) then
                                $:GPU_LOOP(parallelism='[seq]')
                                do i = 1, ${NS}$
                                    nn_state(j, k, l, i, 3 - cur) = nn_y(${NPO}$ + i)
                                end do
                            end if
                        #:endif
                    end do
                end do
            end do
            $:END_GPU_PARALLEL_LOOP()

        end subroutine s_compute_nn_source

        !> The CSF curvature times the cell width in every interior cell, from the colour function over the stencil
        !! (m_surface_tension divides by the width).
        !! @param q_prim_vf  Primitive variables; the model reads the colour function
        !! @param kappa_h    Curvature times the cell width, interior cells (out)
        subroutine s_compute_nn_curvature(q_prim_vf, kappa_h)

            type(scalar_field), dimension(sys_size), intent(in) :: q_prim_vf
            type(scalar_field), dimension(1), intent(inout)     :: kappa_h
            real(wp), dimension(${NN_N_IN}$)                    :: nn_x
            real(wp), dimension(${NN_N_OUT}$)                   :: nn_y
            integer                                             :: i, q, j, k, l, dj, dk, dl

            $:GPU_PARALLEL_LOOP(collapse=3, private='[i, q, j, k, l, dj, dk, dl, nn_x, nn_y]')
            do l = 0, p
                do k = 0, n
                    do j = 0, m
                        $:nn_gather()
                        call nn_infer(nn_x, nn_y)
                        kappa_h(1)%sf(j, k, l) = nn_y(1)
                    end do
                end do
            end do
            $:END_GPU_PARALLEL_LOOP()

        end subroutine s_compute_nn_curvature
    #:else
        implicit none
    #:endif
end module m_nn
