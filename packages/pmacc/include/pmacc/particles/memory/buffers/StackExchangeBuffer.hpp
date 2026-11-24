/* Copyright 2013-2024 Felix Schmitt, Rene Widera, Benjamin Worpitz
 *
 * This file is part of PMacc.
 *
 * PMacc is free software: you can redistribute it and/or modify
 * it under the terms of either the GNU General Public License or
 * the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PMacc is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License and the GNU Lesser General Public License
 * for more details.
 *
 * You should have received a copy of the GNU General Public License
 * and the GNU Lesser General Public License along with PMacc.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "pmacc/Environment.hpp"
#include "pmacc/assert.hpp"
#include "pmacc/memory/buffers/Exchange.hpp"
#include "pmacc/particles/frame_types.hpp"
#include "pmacc/particles/memory/boxes/ExchangePopDataBox.hpp"
#include "pmacc/particles/memory/boxes/ExchangePushDataBox.hpp"
#include "pmacc/particles/memory/buffers/ExchangeCounters.hpp"

#include <cstdint>
#include <limits>
#include <utility>

#include <caravan/alpaka.hpp>

namespace pmacc
{
    namespace detail
    {
        //! logical size of the buffer the MPI transfers work on
        template<typename T_Exchange>
        size_t transportSize(T_Exchange& exchange)
        {
            if(::pmacc::Environment<>::get().isMpiDirectEnabled())
                return exchange.getDeviceBuffer().size();
            return exchange.getHostBuffer().size();
        }

        //! capacity of the buffer the MPI transfers work on
        template<typename T_Exchange>
        size_t transportCapacity(T_Exchange& exchange)
        {
            if(::pmacc::Environment<>::get().isMpiDirectEnabled())
                return exchange.getDeviceBuffer().capacityND().productOfComponents();
            return exchange.getHostBuffer().capacityND().productOfComponents();
        }
    } // namespace detail

    /** Send view of a (border frame, exchange index) pair.
     *
     * Borrows the two exchanges and the persistent counter block of one send direction;
     * the owning ParticlesBuffer must outlive this view. The counter block is the only
     * carrier of the pack result: reset() hands it to the packing kernel, publish() copies
     * it back and stamps the transport lengths of both exchange buffers.
     */
    template<class FRAME, class FRAMEINDEX, unsigned DIM, unsigned T_CommDim = DIM>
    class SendExchangeStack
    {
    public:
        SendExchangeStack(
            Exchange<FRAME, DIM1, T_CommDim>& stack,
            Exchange<FRAMEINDEX, DIM1, T_CommDim>& stackIndexer,
            ExchangeCounters& counters)
            : stack(stack)
            , stackIndexer(stackIndexer)
            , counters(counters)
        {
        }

        /**
         * Returns a PushDataBox for the internal DeviceBuffer.
         *
         * @return PushDataBox for device buffer
         */
        ExchangePushDataBox<vint_t, FRAME, DIM> getDeviceExchangePushDataBox()
        {
            auto const maxSize = stack.getDeviceBuffer().capacityND().productOfComponents();
            PMACC_ASSERT(maxSize <= static_cast<size_t>(std::numeric_limits<vint_t>::max()));
            return ExchangePushDataBox<vint_t, FRAME, DIM>(
                stack.getDeviceBuffer().data(),
                counters.deviceData(ExchangeCounter::payload),
                static_cast<vint_t>(maxSize),
                PushDataBox<vint_t, FRAMEINDEX>(
                    stackIndexer.getDeviceBuffer().data(),
                    counters.deviceData(ExchangeCounter::indexEntries)));
        }

        /** Lazily zero both device counters; the returned sender retains the allocation. */
        [[nodiscard]] auto reset()
        {
            return counters.reset();
        }

        /** Lazily publish both counters and stamp them as the transport lengths.
         *
         * The exchanges are owned by the ParticlesBuffer and outlive the operation; this
         * view is a temporary and is never captured.
         */
        [[nodiscard]] auto publish()
        {
            auto* payloadBuffer = &stack.getDeviceBuffer();
            auto* indexBuffer = &stackIndexer.getDeviceBuffer();
            auto* counterBlock = &counters;
            return counters.publish()
                   | caravan::then(
                       [payloadBuffer, indexBuffer, counterBlock]
                       {
                           payloadBuffer->setSizeHostSide(counterBlock->hostValue(ExchangeCounter::payload));
                           indexBuffer->setSizeHostSide(counterBlock->hostValue(ExchangeCounter::indexEntries));
                       });
        }

        //! number of border frames produced by the last completed pack kernel
        size_t payloadCount() const
        {
            return counters.hostValue(ExchangeCounter::payload);
        }

        //! number of exchange index entries produced by the last completed pack kernel
        size_t indexCount() const
        {
            return counters.hostValue(ExchangeCounter::indexEntries);
        }

        //! maximum number of border frames one chunk can carry
        size_t maxPayloadCount()
        {
            return detail::transportCapacity(stack);
        }

    private:
        Exchange<FRAME, DIM1, T_CommDim>& stack;
        Exchange<FRAMEINDEX, DIM1, T_CommDim>& stackIndexer;
        ExchangeCounters& counters;
    };

    /** Receive view of a (border frame, exchange index) pair.
     *
     * Borrows the two exchanges; the owning ParticlesBuffer must outlive this view. The
     * received lengths live in the exchanges' logical sizes, set from the MPI metadata.
     */
    template<class FRAME, class FRAMEINDEX, unsigned DIM, unsigned T_CommDim = DIM>
    class ReceiveExchangeStack
    {
    public:
        ReceiveExchangeStack(
            Exchange<FRAME, DIM1, T_CommDim>& stack,
            Exchange<FRAMEINDEX, DIM1, T_CommDim>& stackIndexer)
            : stack(stack)
            , stackIndexer(stackIndexer)
        {
        }

        /**
         * Returns a PopDataBox for the internal DeviceBuffer.
         *
         * @return PopDataBox for device buffer
         */
        ExchangePopDataBox<vint_t, FRAME, DIM> getDeviceExchangePopDataBox()
        {
            return ExchangePopDataBox<vint_t, FRAME, DIM>(
                stack.getDeviceBuffer().getDataBox(),
                stackIndexer.getDeviceBuffer().getDataBox());
        }

        //! number of received border frames
        size_t payloadCount()
        {
            return detail::transportSize(stack);
        }

        //! number of received exchange index entries
        size_t indexCount()
        {
            return detail::transportSize(stackIndexer);
        }

        //! maximum number of border frames one chunk can carry
        size_t maxPayloadCount()
        {
            return detail::transportCapacity(stack);
        }

    private:
        Exchange<FRAME, DIM1, T_CommDim>& stack;
        Exchange<FRAMEINDEX, DIM1, T_CommDim>& stackIndexer;
    };
} // namespace pmacc
