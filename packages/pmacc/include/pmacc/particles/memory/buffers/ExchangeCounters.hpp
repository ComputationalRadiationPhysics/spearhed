/* This file is part of PMacc.
 * SPDX-License-Identifier: MPL-2.0
 */
#pragma once

#include "pmacc/Environment.hpp"
#include "pmacc/assert.hpp"
#include "pmacc/dimensions/DataSpace.hpp"
#include "pmacc/particles/frame_types.hpp"
#include "pmacc/types.hpp"

#include <cstdint>
#include <utility>

#include <caravan/alpaka.hpp>

namespace pmacc
{
    //! Counter slots of one particle send direction.
    enum class ExchangeCounter : uint32_t
    {
        payload = 0u, //!< Number of pushed border frames.
        indexEntries, //!< Number of pushed per-supercell exchange index entries.
        numCounters //!< Number of slots; not a counter slot itself.
    };

    /** Payload and index-entry counters written by the pack kernel and read back on the host.
     *
     * Both counters share one device allocation and one mapped host allocation. reset() clears
     * the device counters before packing; publish() copies the result to the host snapshot.
     * Read hostValue() only after publish() completes.
     *
     * Use atomic writes when several device threads update the same counter.
     */
    class ExchangeCounters
    {
        static constexpr auto numCounters = static_cast<MemIdxType>(ExchangeCounter::numCounters);
        using DeviceCounters = decltype(alpaka::onHost::alloc<vint_t>(
            std::declval<ComputeDevice>(),
            std::declval<alpaka::Vec<MemIdxType, 1u>>()));
        using HostCounters = decltype(alpaka::onHost::allocMapped<vint_t>(
            std::declval<HostDevice>(),
            std::declval<alpaka::Vec<MemIdxType, 1u>>()));

        //! Extent of the counter allocation, shared by the device and host copies.
        auto extents() const
        {
            return ::alpaka::onHost::getExtents(deviceCounters);
        }

    public:
        ExchangeCounters()
            : deviceCounters(
                  alpaka::onHost::alloc<vint_t>(
                      manager::Device<ComputeDevice>::get().current(),
                      MemSpace<DIM1>(numCounters).toAlpakaMemVec()))
            , hostCounters(
                  alpaka::onHost::allocMapped<vint_t>(
                      manager::Device<HostDevice>::get().current(),
                      MemSpace<DIM1>(numCounters).toAlpakaMemVec()))
        {
        }

        /** Device counter storage for kernels; authoritative between reset() and publish(). */
        vint_t* deviceData(ExchangeCounter slot)
        {
            return ::alpaka::onHost::data(deviceCounters) + slotIndex(slot);
        }

        /** Published counter value; authoritative after publish() completed. */
        vint_t hostValue(ExchangeCounter slot) const
        {
            return ::alpaka::onHost::data(hostCounters)[slotIndex(slot)];
        }

        /** Lazily zero all device counters; the allocation is retained by the sender. */
        [[nodiscard]] auto reset()
        {
            return caravan::alpaka::fill(deviceCounters, std::uint8_t{0});
        }

        /** Queue variant of reset(), for callers composing an explicit queue. */
        template<typename T_Queue>
        [[nodiscard]] auto reset(T_Queue& queue)
        {
            return caravan::alpaka::fill(queue, deviceCounters, std::uint8_t{0});
        }

        /** Lazily copy all device counters into the host snapshot. */
        [[nodiscard]] auto publish()
        {
            return caravan::alpaka::copy(hostCounters, deviceCounters, extents());
        }

        /** Queue variant of publish(), for callers composing an explicit queue. */
        template<typename T_Queue>
        [[nodiscard]] auto publish(T_Queue& queue)
        {
            return caravan::alpaka::copy(queue, hostCounters, deviceCounters, extents());
        }

    private:
        static MemIdxType slotIndex(ExchangeCounter slot)
        {
            auto const index = static_cast<MemIdxType>(slot);
            PMACC_ASSERT(index < numCounters);
            return index;
        }

        DeviceCounters deviceCounters;
        HostCounters hostCounters;
    };
} // namespace pmacc
